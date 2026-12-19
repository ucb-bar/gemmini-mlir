"""Compile a static mixed Merlin interface with counted Gemmini dispatches."""

from argparse import ArgumentParser
from math import prod
from pathlib import Path

from xdsl.dialects import builtin
from xdsl.rewriter import Rewriter

from conversion.input_to_matrix import dense_panels as panel_overlap
from conversion.input_to_matrix import dense_panel_policy as panel_policy, direct_conv, rolling_conv, shared, window
from conversion.input_to_matrix.raw_matmul import SCHEDULES, emit
from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.compiler import interface
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.contracts import load_design
from merlin.contracts.isa.policy import forbidden, refuse
from merlin.contracts.numerics.arithmetic import bounded_signed_dot
from merlin.infra.processes import run
from merlin.runtime.device_calls import connect
from merlin.runtime.host_calls import compile_host_graph, replace_with_call
from merlin.runtime.toolchain import Tools


MATRIX_COMMANDS = ("FLUSH", "CONFIG", "MVIN", "MVIN2", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT")
ROLLING_SCHEDULES = ("rolling", "rolling_grouped")
CONVOLUTION_SCHEDULES = ("im2col", "direct", "direct_overlap", *ROLLING_SCHEDULES)


def supports_region(region):
    """The dispatches this compiler can consume after Merlin placement."""
    params = region["parameters"]
    if params.keys() & {"row_stack", "column_stack", "batch_products", "row_batches"}:
        return False
    if params.get("relu") and ("scale" not in params or params["scale"] < 0):
        return False
    if (geometry := params.get("direct_convolution")) is not None:
        from merlin.compiler.discovery.convolution_window import Window2D, fits_index_width

        fields = {key: tuple(value) for key, value in geometry.items() if key != "filters"}
        return fits_index_width(Window2D(**fields), geometry["filters"], 32)
    return ("retain" not in params or params["retain"] == "rhs" and not
            params.keys() & {"batch", "bias_argument"})


def _legacy_product(dispatch):
    block = dispatch.regions[0].block
    if tuple(map(interface.op_name, block.ops)) not in (
        (interface.MATMUL, interface.COMMIT, interface.YIELD),
        (interface.CONV2D, interface.COMMIT, interface.YIELD),
    ):
        raise ValueError("the native matrix lowering requires one product and one commit")
    product, commit, end = block.ops
    if (tuple(product.operands) != tuple(block.args) or tuple(commit.operands) != tuple(product.results)
            or tuple(end.operands) != tuple(commit.results)):
        raise ValueError("the native matrix lowering requires materialized operands and results in ABI order")
    params = {}
    if len(product.operands) == 3:
        params["bias_argument"] = 2
    if scale := commit.attributes.get("scale"):
        params["scale"] = scale.value.data
    if any(name.data == "relu" for name in commit.attributes["epilogue"]):
        params["relu"] = True
    return params


def _product(dispatch, design, placed=None):
    """Admit a single product with an exact, synchronous readout."""
    attrs = placed.attributes if placed is not None else dispatch.attributes
    mapping = attrs["mapping"].data
    if attrs["unit"].data != design.name or mapping != "matmul":
        raise ValueError("the native matrix lowering requires the selected Gemmini mapping")
    if tuple(attrs["resident_results"].get_values()):
        raise ValueError("the native matrix lowering requires materialized results")
    arguments = dispatch.operands
    if placed is None and "body" not in attrs:
        params = _legacy_product(dispatch)
    elif "window" in attrs:
        params = {"bias_argument": 2, "scale": 1.0} if len(arguments) == 3 else {}
    else:
        from merlin.compiler.interface import structured

        product, = placed.projections() if placed is not None else structured.projections(dispatch)
        indices = product.operands if product.bias is None else (*product.operands, product.bias)
        arguments = tuple(dispatch.operands[i] for i in indices)
        params = {} if product.scale is None else {"scale": product.scale}
        if product.bias is not None:
            params["bias_argument"] = 2
        if product.relu:
            params["relu"] = True
    if "scale" in params:
        shared.check_gain(params["scale"])
    if "relu" in params:
        if "scale" not in params or params["scale"] < 0:
            raise ValueError("Gemmini can move ReLU across a scaled readout only with a nonnegative scale")
    bindings = design.software["readout_bindings"][mapping]
    exit_binding = bindings["scaled" if "scale" in params else "raw"]
    if ("bias_argument" in params and not any("bias_preload" in row for row in bindings.values())
            or "relu" in params and "relu_after_narrow" not in exit_binding):
        raise ValueError("the design has no matching Gemmini bias or activation binding")
    return mapping, params, arguments


def compile_mixed(source, design_path, destination, *, schedule="stream_tiles", convolution="im2col",
                  shared_rhs="stream", facts=None, timeout=300, convolution_policy=None,
                  dense_panels=False, dense_panel_policy=None):
    """Emit one host object and device routines from the pinned interface."""
    design = load_design(design_path)
    source_text = source.read_text()
    if convolution not in CONVOLUTION_SCHEDULES:
        raise ValueError(f"unknown convolution schedule {convolution!r}")
    if shared_rhs not in ("stream", "panels", "row-joined"):
        raise ValueError(f"unknown shared RHS schedule {shared_rhs!r}")
    if dense_panel_policy is not None and (dense_panels or schedule != panel_policy.BASELINE):
        raise ValueError("the frozen dense panel policy compares against stream_tiles and cannot use an explicit override")
    panel_digest = panel_policy.policy_digest(dense_panel_policy) if dense_panel_policy is not None else None
    module = ir.parse(source_text)
    module.verify()
    from merlin.compiler.placement import outlined

    placed_calls, placed_program = {}, None
    if outlined.UNITS in module.attributes:
        from merlin.oot.placement import PlacedProgram

        census = outlined.verify(module, [design])
        placed_calls = {row.call: row for row in outlined.dispatches(module)}
        placed_program = PlacedProgram(source_text, design)
        units = module.attributes[outlined.UNITS]
    else:
        census = interface.verify(module, [design])
        units = module.attributes.pop("merlin_iface.units")
        if module.attributes.pop("merlin_iface.tile_reuse", builtin.ArrayAttr([])):
            raise ValueError("the mixed interface has cross-call device residency")
        module.attributes.pop("merlin_iface.program")
    if convolution in ROLLING_SCHEDULES and not any(
        row.schedule == "direct_convolution" for row in placed_calls.values()
    ):
        raise ValueError(f"{convolution} requires a checked direct convolution in standard placed MLIR")
    if convolution_policy is not None and (placed_program is None or convolution not in ("direct", "direct_overlap")):
        raise ValueError("a convolution policy requires placed MLIR and a direct baseline")
    mapping = design.software["mappings"].get("matmul", {})
    if (design.name != "gemmini" or mapping.get("tile") != [16, 16, 16] or mapping["transpose_weights"]
            or design.memory(mapping["operand_storage"])["rows"] < 32):
        raise ValueError("the native raw path requires Gemmini's signed-byte DIM16 mapping")
    commands = {row["id"] for row in design.isa["instructions"]}
    policy = forbidden(design)
    used = set(MATRIX_COMMANDS)
    if not used <= commands:
        raise ValueError("the Gemmini ISA does not declare every matrix command")
    refuse(policy, used, "the mixed Gemmini compiler")
    if units != builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)}):
        raise ValueError("the mixed interface must pin the selected Gemmini design")
    panel_platform, panel_refusal = None, None
    panel_request = "dense_panel_policy" if dense_panel_policy is not None else "dense_panels"
    if (dense_panels or dense_panel_policy is not None) and placed_program is not None:
        try:
            panel_platform = panel_overlap.select_platform(design, facts)
        except panel_overlap.PanelsUnavailable as error:
            panel_refusal = str(error)
    destination.mkdir(parents=True, exist_ok=False)
    tools = Tools.find()
    if tools.chipyard is None:
        raise ValueError("the mixed Gemmini compiler requires the Gemmini Chipyard header checkout")
    panel_identity = None
    if dense_panel_policy is not None and panel_platform is not None:
        panel_identity = panel_policy.identity(design, panel_platform, tools)

    from merlin.oot.repository import command_scf

    dispatches, routines, fused_dispatches, command_programs = [], {}, [], []
    operand_transposes = {}
    operations = placed_calls if placed_program is not None else ir.entry_function(module).body.block.ops
    for op in list(operations):
        placed = placed_calls.get(op)
        if interface.op_name(op) == "merlin_iface.tile":
            raise ValueError("the mixed raw path requires a dispatch, not a bound tile")
        if placed is None and interface.op_name(op) != interface.DISPATCH:
            continue
        symbol = f"merlin_gemmini_dispatch_{len(dispatches)}"
        attrs = placed.attributes if placed is not None else op.attributes
        sites = [value.data for value in attrs["sites"]]
        retained = getattr(attrs.get("retain"), "data", None)
        if retained == "rhs" or (placed is None and sum(interface.op_name(child) == interface.MATMUL
                                                       for child in op.regions[0].block.ops) > 1):
            panel_receipt = {} if shared_rhs != "stream" else None
            command_program = {}
            arguments, routines[symbol] = shared.lower(
                op, design, symbol, placed=placed, panel_receipt=panel_receipt, command_program=command_program,
                facts=facts, row_join=shared_rhs == "row-joined",
            )
            if command_program:
                command_programs.append(command_scf.publish(destination, placed, len(dispatches), symbol,
                                                            **command_program))
            if placed is None:
                replace_with_call(module, op, symbol, arguments=arguments)
            path = "shared_rhs"
            if panel_receipt:
                path = "shared_rhs_row_join" if shared_rhs == "row-joined" else "shared_rhs_panels"
            dispatches.append({"symbol": symbol, "path": path,
                               "sites": sites, **({"panel_schedule": panel_receipt} if panel_receipt else {})})
            continue
        mapping_name, params, arguments = _product(op, design, placed)
        if "bias_argument" in params:
            if "MVIN3" not in commands:
                raise ValueError("the Gemmini ISA does not declare the bias load channel")
            refuse(policy, ("MVIN3",), "the Gemmini bias preload")
        direct = getattr(attrs.get("schedule"), "data", None) == "direct_convolution"
        if placed is not None:
            conv = placed.window() if direct else None
        else:
            conv = window.match(op) if direct or (convolution != "im2col" and not params) else None
        if direct and conv is None:
            raise ValueError("selected direct convolution has no exact window lowering")
        path, specialization = "matmul", {}
        if conv is not None:
            m = conv.window.input_shape[0] * prod(conv.window.output_spatial)
            k = prod(conv.window.kernel) * conv.window.input_shape[-1]
            n = conv.filters
            if conv.transpose_output:
                m, n = n, m
            narrowed = "bias_argument" in params and params.get("scale") == 1.0 and "relu" not in params
            if params and not narrowed:
                raise ValueError("unsupported direct convolution epilogue")
            # Saved flattened interfaces can still use the old late epilogue route.
            legacy = (placed is None and "body" not in attrs
                      and interface.op_name(op.regions[0].block.first_op) != interface.CONV2D)
            fused = window.epilogue(conv, op) if legacy and not params else None
            path = "direct_overlap" if convolution == "direct_overlap" else "direct"
            preference = convolution
            if convolution_policy is not None:
                from conversion.input_to_matrix.convolution_policy import select

                preference = select(convolution_policy, design, conv, mapping_name, narrowed=narrowed,
                                    baseline=convolution, legal=ROLLING_SCHEDULES)
            if preference in ROLLING_SCHEDULES:
                source_identity = sha256_text(ir.print_custom(placed.function))
                try:
                    routine, rolling_ir, receipt = rolling_conv.emit(
                        conv, design, mapping_name, symbol, source_identity, fused=narrowed,
                        group_rows=preference == "rolling_grouped",
                    )
                except rolling_conv.RollingUnavailable as error:
                    specialization = {"schedule_fallback": {"requested": preference, "reason": str(error)}}
                else:
                    routines[symbol] = routine
                    artifact_name = f"rolling-{len(dispatches)}.mlir"
                    (destination / artifact_name).write_text(rolling_ir)
                    specialization = {"rolling_window": {**receipt, "artifact": artifact_name}}
                    path = preference
            if convolution_policy is not None:
                from merlin.common.digest import canonical_sha256

                specialization["convolution_policy"] = {
                    "sha256": canonical_sha256(convolution_policy), "preferred": preference, "realized": path,
                }
            if path not in ROLLING_SCHEDULES:
                routines[symbol], view = direct_conv.emit(
                    conv, design, mapping_name, symbol, drain=path == "direct",
                    fused=narrowed or fused is not None,
                )
                if view is not None:
                    specialization["pointwise_dense_view"] = view
            if placed is None:
                arguments = window.operands(conv, op, operand_transposes)
                if narrowed:
                    replace_with_call(module, op, symbol, arguments=[*arguments, op.operands[2]])
                elif fused is not None:
                    replace_with_call(module, fused.root, symbol, arguments=[*arguments, fused.bias])
                    fused_dispatches.append(op)
                    params.update(bias_argument=2, scale=1.0)
                elif conv.transpose_output:
                    replace_with_call(module, op, symbol, arguments=arguments, restore=window.restore,
                                      result_types=[builtin.TensorType(builtin.i32, (n, m))])
                else:
                    replace_with_call(module, op, symbol, arguments=arguments)
        else:
            lhs, rhs = (arg.type.get_shape() for arg in arguments[:2])
            if len(lhs) not in (2, 3) or min(*lhs, *rhs) < 1 or not bounded_signed_dot(design, mapping_name, lhs[-1]):
                raise ValueError("a raw mixed dispatch requires a bounded rank-two or rank-three signed product")
            m, k, n = (*lhs[-2:], rhs[-1])
            if len(lhs) == 3:
                params["batch"] = lhs[0]
            if dense_panels or dense_panel_policy is not None:
                if placed is None or params:
                    reason = "overlap requires one outlined rank-two product with a raw INT32 result"
                else:
                    reason = panel_refusal
                if reason is None:
                    try:
                        if dense_panel_policy is not None:
                            if not panel_policy.whole_entry(module, placed):
                                raise panel_overlap.PanelsUnavailable("the timing policy requires one isolated entry dispatch")
                            panel_source = panel_overlap.read_problem(placed, design)
                            profile = panel_policy.profile(placed, panel_source)
                            preferred, reason = panel_policy.preference(dense_panel_policy, panel_identity, profile)
                            specialization["dense_panel_policy"] = {"profile": profile, "preferred": preferred}
                            if not preferred:
                                raise panel_overlap.PanelsUnavailable(reason)
                        selected, panel_report = panel_overlap.lower(placed, design, symbol, panel_platform)
                    except panel_overlap.PanelsUnavailable as error:
                        reason = str(error)
                    else:
                        if selected is not None:
                            routines[symbol], command_program = selected
                            command_programs.append(command_scf.publish(
                                destination, placed, len(dispatches), symbol, **command_program,
                            ))
                            specialization["dense_panels"] = {"platform": panel_platform, "schedule": panel_report}
                            path = "matmul_two_window"
                        else:
                            reason = panel_report["reason"]
                            specialization["dense_panel_search"] = panel_report
                if reason is not None:
                    specialization["schedule_fallback"] = {"requested": panel_request, "reason": reason}
            if path == "matmul":
                routines[symbol] = emit(m, k, n, design, mapping_name, schedule=schedule, parameters=params, symbol=symbol)
            if placed is None:
                replace_with_call(module, op, symbol, arguments=arguments)
        dispatches.append({"symbol": symbol, "shape_mkn": (m, k, n), "path": path, **params,
                           "sites": sites, **specialization})
    if not dispatches:
        raise ValueError("the mixed native compiler requires at least one physical dispatch")

    if placed_program is not None:
        symbols = {index: symbol for index, symbol in enumerate(routines)}
        connect(module, placed_program.contracts(), symbols, program_schedule=placed_program.schedule.record())
        host_graph = destination / "host.graph.mlir"
        host_graph.write_text(ir.print_generic(module))
        module.attributes.pop(outlined.UNITS)
        module.attributes.pop(outlined.REUSE, None)
    else:
        eliminate_dead(ir.entry_function(module))
        for dispatch in fused_dispatches:
            Rewriter.erase_op(dispatch)
        eliminate_dead(ir.entry_function(module))
    host, scratch = compile_host_graph(module, destination, tools, timeout=timeout)
    include = tools.chipyard / "generators/gemmini/software/gemmini-rocc-tests"
    dispatches_source = destination / "dispatches.c"
    dispatches_source.write_text("\n".join(routines.values()))
    device = dispatches_source.with_suffix(".o")
    run([tools.cc, *tools.cflags, f"-I{include}", "-c", dispatches_source, "-o", device], timeout=timeout)
    artifact = destination / "forward.o"
    run([tools.cc, "-nostdlib", "-r", host, device, "-o", artifact], timeout=timeout)
    record = {"schema": "gemmini.mixed_native.v1", "abi": "merlin.c", "artifact": artifact.name,
              "artifact_sha256": sha256_file(artifact), "input_sha256": sha256_file(source),
              "design_sha256": design.sha256, "schedule": schedule, "convolution": convolution, "dispatches": dispatches,
              "census": census, "host_temporary_bytes": scratch}
    if dense_panels:
        record["dense_panel_policy"] = "experimental_two_window"
    if panel_digest is not None:
        record["dense_panel_policy"] = {"sha256": panel_digest,
                                        "runner": dense_panel_policy.get("runner"), "identity": panel_identity}
    if placed_program is not None:
        from merlin.oot.repository.dispatch_checks import verify_program

        executable = tools.bin / f"{tools.cc.name.removesuffix('-gcc')}-nm"
        table = run([executable, "--defined-only", "--format=posix", device], timeout=timeout)
        definitions = {fields[0] for line in table.output.splitlines()
                       if len(fields := line.split()) >= 2 and fields[1].lower() == "t"}
        proof = verify_program(source_text, host_graph.read_text(),
                               {str(index): symbol for index, symbol in symbols.items()}, device_symbols=definitions)
        proof["device_object_sha256"] = sha256_file(device)
        write_pretty_json(destination / "program-schedule-lowering.json", proof)
        record["program_schedule_lowering"] = "program-schedule-lowering.json"
        if command_programs:
            record["program_bindings"] = {str(index): symbol for index, symbol in symbols.items()}
            record[command_scf.FIELD] = command_programs
            command_scf.verify_and_write(
                destination, record, source_text, design, defined=definitions,
                emitted={"device_source": dispatches_source.name, "device_object": device.name},
            )
            record["command_scf_lowering"] = command_scf.FILENAME
    write_pretty_json(destination / "mixed.json", record)
    return record


def compile_bundle(bundle, design_path, destination, plan, *, schedule="stream_tiles", convolution="im2col",
                   structured_dispatches=False,
                   outlined_dispatches=None, shared_rhs="stream", facts=None, convolution_policy=None,
                   dense_panels=False, dense_panel_policy=None):
    """Apply one checked compiler plan to a PyTorch capture and emit RV64 objects."""
    from merlin.compiler.pipeline import load_plan, lower, write
    from merlin.oot.repository.hooks import production_plan_problem

    resolved = load_plan(plan)
    if problem := production_plan_problem(resolved):
        raise ValueError(problem)
    programs = lower(bundle, [load_design(design_path)], resolved, keep_stages=True,
                     supports_region=supports_region, structured=structured_dispatches, outlined=outlined_dispatches)
    destination.mkdir(parents=True, exist_ok=False)
    write(programs, destination, resolved)
    for program in programs:
        directory = destination / program.name
        compile_mixed(directory / "interface.mlir", design_path, directory / "native", schedule=schedule,
                      convolution=convolution, shared_rhs=shared_rhs, facts=facts, convolution_policy=convolution_policy,
                      dense_panels=dense_panels, dense_panel_policy=dense_panel_policy)
    return programs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedule", choices=SCHEDULES, default=SCHEDULES[0])
    parser.add_argument("--shared-rhs", choices=("stream", "panels", "row-joined"), default="stream")
    parser.add_argument("--facts", type=Path, help="pinned RTL facts JSON for bounded device epochs")
    dense_mode = parser.add_mutually_exclusive_group()
    dense_mode.add_argument("--dense-panels", action="store_true",
                            help="try experimental checked two-window scheduling for raw outlined INT8 matmul")
    dense_mode.add_argument("--dense-panel-policy", type=Path,
                            help="apply a frozen paired timing preference for two-window dense scheduling")
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--structured-dispatches", action="store_true",
                          help="emit standard MLIR dispatch bodies when compiling a bundle with --plan")
    boundary.add_argument("--outlined-dispatches", dest="outlined_dispatches", action="store_true", default=None,
                          help="use placed standard MLIR functions (the default with --plan)")
    boundary.add_argument("--legacy-dispatches", dest="outlined_dispatches", action="store_false",
                          help="replay the historical dispatch format with --plan")
    parser.add_argument("--plan", type=Path, help="compile a capture bundle with a reusable Merlin plan")
    parser.add_argument("--convolution", choices=CONVOLUTION_SCHEDULES, default="im2col")
    parser.add_argument("--convolution-policy", type=Path, help="frozen preferences for verified convolution windows")
    parser.add_argument("--tune-convolution", nargs=2, metavar=("INPUTS_NPZ", "GOLDENS_NPZ"), type=Path,
                        help="compare schedules on placed MLIR with independent arrays keyed by ABI order")
    args = parser.parse_args()
    policy, dense_policy = None, None
    if args.convolution_policy or args.dense_panel_policy:
        from merlin.oot.grading.measurement import read

        policy = read(args.convolution_policy) if args.convolution_policy else None
        dense_policy = read(args.dense_panel_policy) if args.dense_panel_policy else None
    if dense_policy is not None and args.schedule != panel_policy.BASELINE:
        parser.error("a dense panel policy requires --schedule stream_tiles")
    if args.tune_convolution:
        if (policy is not None or args.plan is not None or args.facts is not None or args.convolution != "im2col"
                or args.shared_rhs != "stream" or args.schedule != SCHEDULES[0] or args.dense_panels or dense_policy is not None):
            parser.error("convolution tuning takes one placed program and chooses its own schedule")
        from numpy import load

        from conversion.input_to_matrix.convolution_tuning import tune_mixed_convolution

        def arrays(archive):
            with load(archive, allow_pickle=False) as source:
                keys = [f"arr_{index}" for index in range(len(source.files))]
                if set(keys) != set(source.files):
                    raise ValueError("tuning archives must store sequential arrays arr_0, arr_1, … in ABI order")
                return [source[key] for key in keys]

        inputs, goldens = (arrays(path) for path in args.tune_convolution)
        result = tune_mixed_convolution(args.input, args.design, args.out, inputs, goldens)
        print(args.out / result["artifact"])
        return
    if (args.structured_dispatches or args.outlined_dispatches is not None) and args.plan is None:
        parser.error("select a dispatch format with --plan")
    if args.plan is not None:
        compile_bundle(args.input, args.design, args.out, args.plan, schedule=args.schedule,
                       convolution=args.convolution,
                       structured_dispatches=args.structured_dispatches, outlined_dispatches=args.outlined_dispatches,
                       shared_rhs=args.shared_rhs, facts=args.facts, convolution_policy=policy,
                       dense_panels=args.dense_panels, dense_panel_policy=dense_policy)
    else:
        compile_mixed(args.input, args.design, args.out, schedule=args.schedule, convolution=args.convolution,
                      shared_rhs=args.shared_rhs, facts=args.facts, convolution_policy=policy,
                      dense_panels=args.dense_panels, dense_panel_policy=dense_policy)


if __name__ == "__main__":
    main()
