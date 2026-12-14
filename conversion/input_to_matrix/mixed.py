"""Compile a static mixed Merlin interface with counted Gemmini dispatches."""

from argparse import ArgumentParser
from pathlib import Path

from xdsl.dialects import builtin
from xdsl.rewriter import Rewriter

from conversion.input_to_matrix import direct_conv, shared, window
from conversion.input_to_matrix.raw_matmul import SCHEDULES, emit
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler import interface
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.contracts import load_design
from merlin.contracts.isa.policy import forbidden, refuse
from merlin.contracts.numerics.arithmetic import bounded_signed_dot
from merlin.infra.processes import run
from merlin.runtime.abi import signature
from merlin.runtime.artifact import _check_signature, llvm_tool
from merlin.runtime.host_calls import bufferize, replace_with_call
from merlin.runtime.static import HOST_TEMPORARY_ALIGNMENT
from merlin.runtime.toolchain import Tools


MATRIX_COMMANDS = ("FLUSH", "CONFIG", "MVIN", "MVIN2", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT")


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


def _product(dispatch, design):
    """Admit a single product with an exact, synchronous readout."""
    mapping = dispatch.attributes["mapping"].data
    if dispatch.attributes["unit"].data != design.name or mapping != "matmul":
        raise ValueError("the native matrix lowering requires the selected Gemmini mapping")
    block = dispatch.regions[0].block
    if tuple(map(interface.op_name, block.ops)) != (interface.MATMUL, interface.COMMIT, interface.YIELD):
        raise ValueError("the native matrix lowering requires one product and one commit")
    product, commit, end = block.ops
    if (tuple(product.operands) != tuple(block.args) or tuple(commit.operands) != tuple(product.results)
            or tuple(end.operands) != tuple(commit.results)
            or tuple(dispatch.attributes["resident_results"].get_values())):
        raise ValueError("the native matrix lowering requires materialized operands and results in ABI order")
    params = {}
    if len(product.operands) == 3:
        params["bias_argument"] = 2
    if scale := commit.attributes.get("scale"):
        params["scale"] = shared.readout_gain(scale)
    if any(name.data == "relu" for name in commit.attributes["epilogue"]):
        if "scale" not in params or params["scale"] < 0:
            raise ValueError("Gemmini can move ReLU across a scaled readout only with a nonnegative scale")
        params["relu"] = True
    bindings = design.software["readout_bindings"][mapping]
    exit_binding = bindings["scaled" if "scale" in params else "raw"]
    if ("bias_argument" in params and not any("bias_preload" in row for row in bindings.values())
            or "relu" in params and "relu_after_narrow" not in exit_binding):
        raise ValueError("the design has no matching Gemmini bias or activation binding")
    return mapping, params


def compile_mixed(source, design_path, destination, *, schedule="stream_tiles", convolution="im2col", timeout=300):
    """Emit one host object and device routines from the pinned interface."""
    design = load_design(design_path)
    source_text = source.read_text()
    if convolution not in ("im2col", "direct", "direct_overlap"):
        raise ValueError(f"unknown convolution schedule {convolution!r}")
    parameters = signature(source_text)
    module = ir.parse(source_text)
    module.verify()
    census = interface.verify(module, [design])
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
    units = module.attributes.pop("merlin_iface.units")
    if units != builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)}):
        raise ValueError("the mixed interface must pin the selected Gemmini design")
    if module.attributes.pop("merlin_iface.tile_reuse", builtin.ArrayAttr([])):
        raise ValueError("the mixed interface has cross-call device residency")
    module.attributes.pop("merlin_iface.program")
    destination.mkdir(parents=True, exist_ok=False)
    tools = Tools.find()
    if tools.chipyard is None:
        raise ValueError("the mixed Gemmini compiler requires the Gemmini Chipyard header checkout")

    dispatches, routines, fused_dispatches = [], {}, []
    operand_transposes = {}
    for op in list(ir.entry_function(module).body.block.ops):
        if interface.op_name(op) == "merlin_iface.tile":
            raise ValueError("the mixed raw path requires a dispatch, not a bound tile")
        if interface.op_name(op) != interface.DISPATCH:
            continue
        symbol = f"merlin_gemmini_dispatch_{len(dispatches)}"
        sites = [value.data for value in op.attributes["sites"]]
        retained = getattr(op.attributes.get("retain"), "data", None)
        if retained == "rhs" or sum(interface.op_name(child) == interface.MATMUL for child in op.regions[0].block.ops) > 1:
            arguments, routines[symbol] = shared.lower(op, design, symbol)
            replace_with_call(module, op, symbol, arguments=arguments)
            dispatches.append({"symbol": symbol, "path": "shared_rhs", "sites": sites})
            continue
        mapping_name, params = _product(op, design)
        if "bias_argument" in params:
            if "MVIN3" not in commands:
                raise ValueError("the Gemmini ISA does not declare the bias load channel")
            refuse(policy, ("MVIN3",), "the Gemmini bias preload")
        lhs, rhs = (arg.type.get_shape() for arg in op.operands[:2])
        if len(lhs) not in (2, 3) or min(*lhs, *rhs) < 1 or not bounded_signed_dot(design, mapping_name, lhs[-1]):
            raise ValueError("a raw mixed dispatch requires a bounded rank-two or rank-three signed product")
        m, k, n = shape = (*lhs[-2:], rhs[-1])
        if len(lhs) == 3:
            params["batch"] = lhs[0]
        direct = getattr(op.attributes.get("schedule"), "data", None) == "direct_convolution"
        conv = window.match(op) if (direct or convolution != "im2col") and not params else None
        if direct and conv is None:
            raise ValueError("selected direct convolution has no exact window lowering")
        path = "matmul"
        if conv is not None:
            fused = window.epilogue(conv, op)
            arguments = window.operands(conv, op, operand_transposes)
            routines[symbol] = direct_conv.emit(conv, design, mapping_name, symbol, drain=convolution != "direct_overlap",
                                                fused=fused is not None)
            if fused is not None:
                replace_with_call(module, fused.root, symbol, arguments=[*arguments, fused.bias])
                fused_dispatches.append(op)
                params.update(bias_argument=2, scale=1.0)
            elif conv.transpose_output:
                replace_with_call(module, op, symbol, arguments=arguments, restore=window.restore,
                                  result_types=[builtin.TensorType(builtin.i32, (n, m))])
            else:
                replace_with_call(module, op, symbol, arguments=arguments)
            path = "direct_overlap" if convolution == "direct_overlap" else "direct"
        else:
            routines[symbol] = emit(m, k, n, design, mapping_name, schedule=schedule, parameters=params, symbol=symbol)
            replace_with_call(module, op, symbol)
        dispatches.append({"symbol": symbol, "shape_mkn": shape, "path": path, **params, "sites": sites})
    if not dispatches:
        raise ValueError("the mixed native compiler requires at least one physical dispatch")

    eliminate_dead(ir.entry_function(module))
    for dispatch in fused_dispatches:
        Rewriter.erase_op(dispatch)
    eliminate_dead(ir.entry_function(module))
    final, scratch = bufferize(module, destination / "host.mlir", destination, timeout=timeout)
    llvm, host = destination / "host.ll", destination / "host.o"
    run([llvm_tool("mlir-translate"), "--mlir-to-llvmir", final, "-o", llvm], timeout=timeout)
    _check_signature(llvm.read_text().replace("@forward_with_scratch(", "@forward("), len(parameters) + bool(scratch))
    run([llvm_tool("llc"), "-O2", "-mtriple=riscv64-unknown-elf", "-mattr=+m,+a,+f,+d,+c",
         "-target-abi=lp64d", "-code-model=medium", "-filetype=obj", llvm, "-o", host], timeout=timeout)

    include = tools.chipyard / "generators/gemmini/software/gemmini-rocc-tests"
    dispatches_source = destination / "dispatches.c"
    dispatches_source.write_text("\n".join(routines.values()))
    sources = [dispatches_source]
    if scratch:
        wrapper = destination / "workspace.c"
        declarations = [f"void *arg{i}" for i in range(len(parameters))]
        arguments = [f"arg{i}" for i in range(len(parameters))]
        wrapper.write_text(f"static _Alignas({HOST_TEMPORARY_ALIGNMENT}) unsigned char scratch[{scratch}];\n"
                           f"extern void forward_with_scratch({', '.join([*declarations, 'void *scratch'])});\n"
                           f"void forward({', '.join(declarations)}) {{\n"
                           f"    forward_with_scratch({', '.join([*arguments, 'scratch'])});\n"
                           "}\n")
        sources.append(wrapper)
    objects = [host]
    for file in sources:
        obj = file.with_suffix(".o")
        run([tools.cc, *tools.cflags, f"-I{include}", "-c", file, "-o", obj], timeout=timeout)
        objects.append(obj)
    artifact = destination / "forward.o"
    run([tools.cc, "-nostdlib", "-r", *objects, "-o", artifact], timeout=timeout)
    record = {"schema": "gemmini.mixed_native.v1", "abi": "merlin.c", "artifact": artifact.name,
              "artifact_sha256": sha256_file(artifact), "input_sha256": sha256_file(source),
              "design_sha256": design.sha256, "schedule": schedule, "convolution": convolution, "dispatches": dispatches,
              "census": census, "host_temporary_bytes": scratch}
    write_pretty_json(destination / "mixed.json", record)
    return record


def compile_bundle(bundle, design_path, destination, plan, *, schedule="stream_tiles"):
    """Apply one checked compiler plan to a PyTorch capture and emit RV64 objects."""
    from merlin.compiler.pipeline import load_plan, lower, write
    from merlin.oot.repository.hooks import production_plan_problem

    resolved = load_plan(plan)
    if problem := production_plan_problem(resolved):
        raise ValueError(problem)
    programs = lower(bundle, [load_design(design_path)], resolved, keep_stages=True,
                     supports_region=supports_region)
    destination.mkdir(parents=True, exist_ok=False)
    write(programs, destination, resolved)
    for program in programs:
        directory = destination / program.name
        compile_mixed(directory / "interface.mlir", design_path, directory / "native", schedule=schedule)
    return programs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedule", choices=SCHEDULES, default=SCHEDULES[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", type=Path, help="compile a capture bundle with a reusable Merlin plan")
    mode.add_argument("--convolution", choices=("im2col", "direct", "direct_overlap"), default="im2col")
    args = parser.parse_args()
    if args.plan is not None:
        compile_bundle(args.input, args.design, args.out, args.plan, schedule=args.schedule)
    else:
        compile_mixed(args.input, args.design, args.out, schedule=args.schedule, convolution=args.convolution)


if __name__ == "__main__":
    main()
