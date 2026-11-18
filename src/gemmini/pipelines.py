"""Canonical Interface lowering and explicit historical source strategies.

Source matching and the retained scheduling strategies construct semantic
Gemmini operations. The common target conversion lowers those operations to
LLVM; no source strategy submits packed instructions directly.
"""

from __future__ import annotations

from gemmini.machine.isa import DATA_ROOT, PACKAGE_ROOT


def compile_interface(source, *, output, llvm_bin=None):
    """Lower canonical Merlin Interface IR without upstream source matching.

    The shared Merlin boundary owns source preparation and its source identities.
    This target service preserves Interface tensor ports while constructing typed
    Gemmini commands; optional native tools affect artifact construction only.
    """
    from dataclasses import replace

    from merlin.compiler.ir.interface_contract import parse_interface
    from gemmini.conversion.from_interface import convert_interface
    from gemmini.conversion.typed import compile_typed
    from gemmini.capabilities import INTERFACE_PIPELINE

    if source.kind != "merlin.interface.v1":
        raise ValueError("normal Gemmini compilation requires canonical Merlin Interface IR")
    target = convert_interface(parse_interface(source.text))
    wrapper = abi = None
    if llvm_bin is not None:
        from gemmini.emit.interface_call import prepare_call

        target, wrapper, abi = prepare_call(target, source)
    result = compile_typed(target, output=output, llvm_bin=llvm_bin, publish=False)
    artifacts = result.artifacts
    if wrapper is not None:
        from merlin.compiler.records import Artifact

        path = result.directory / "call.c"
        path.write_text(wrapper, encoding="utf-8")
        artifacts = (*artifacts, Artifact.from_file(path, kind="c-source", role="wrapper-input"))
    return replace(
        result,
        source_sha256=source.sha256,
        artifacts=artifacts,
        metadata={
            **result.metadata,
            "pipeline": INTERFACE_PIPELINE,
            "input_ir": "merlin.interface.v1",
            "interface_sha256": source.sha256,
            "abi": "logical_tensor_v1",
            "boundary": "original argument pointers followed by caller-owned output pointer",
            **(
                {"c_call_requirements": abi.record(), "completion_admission": "requires_original_platform_validator"}
                if abi is not None
                else {}
            ),
        },
    )


def _compile(source, work, *, selected_buffer=None):
    """Historical direct source route; never selected by normal Interface input."""
    from gemmini.lower.pipeline import compile_buffer
    from gemmini.patterns.frontend import FrontendError, build_direct_program_plan, parse_source

    if selected_buffer is not None:
        cb = _single_device_region(source)
        if cb is None or cb != selected_buffer:
            raise ValueError("selected direct recipe/source changed; explicit replanning required")
    else:
        try:
            cb = parse_source(source)
        except FrontendError:
            if "merlin_iface." in source:
                raise
            cb = _single_device_region(source)
            if cb is None:
                return _mixed(source, work)
    # Every standalone invocation receives a fresh logical address mapping,
    # including interface projections used to compile owned device kernels.
    # Source syntax does not establish translation-cache residency.
    cb.setdefault("params", {})["address_space_boundary"] = True
    cb, artifact = compile_buffer(cb, target_output=work / "module.gemmini.mlir")
    if selected_buffer is not None and not cb.get("declined"):
        for key in ("commands", "source_group_proof", "constants"):
            if cb.get(key) != selected_buffer.get(key):
                raise ValueError("selected direct recipe changed during device lowering")
        if any(cb["tensors"].get(key) != value for key, value in selected_buffer["tensors"].items()):
            raise ValueError("selected direct recipe tensor representation changed during lowering")
    if "merlin_iface." not in source and not cb.get("declined"):
        from xdsl.parser import Parser

        from merlin.compiler.ir.llvm_context import make_llvm_context

        module = Parser(make_llvm_context(), artifact).parse_module()
        entry = next(
            op for op in module.body.block.ops if op.name == "llvm.func" and op.sym_name.data == "kernel_entry"
        )
        count = sum(op.name == "llvm.inline_asm" for op in entry.walk())
        cb = build_direct_program_plan(source, cb, schedule_instruction_count=count)
    return cb, artifact


def _single_device_region(source):
    """Reuse the existing device callback for one completely covered function.

    This is a region-only route. Any extra operation, unused boundary argument,
    result or mixed host seam retains the existing whole-program lowering path.
    Matcher, arithmetic and emitter errors are not swallowed as fallback.
    """
    from merlin.compiler.frontend.linalg_mlir import parse_mlir_text
    from merlin.compiler.selection.knobs import knob

    from gemmini.patterns.regions import discover_regions, source_to_buffer

    module = parse_mlir_text(source)
    module.verify()
    functions = tuple(module.body.block.ops)
    if len(functions) != 1 or functions[0].name != "func.func" or len(functions[0].body.blocks) != 1:
        return None
    block = functions[0].body.block
    if block.last_op is None or block.last_op.name != "func.return":
        return None
    transpose = (
        knob(
            "TRANSPOSE_TRANSFERS",
            default="off",
            values=("off", "on", "device_keys"),
            root=PACKAGE_ROOT,
        )
        != "off"
    )
    regions = discover_regions(module, transpose_transfers=transpose)
    if len(regions) != 1:
        return None
    region = regions[0]
    operations = tuple(block.ops)[:-1]
    if (
        tuple(region.operations) != operations
        or tuple(region.inputs) != tuple(block.args)
        or tuple(region.outputs) != tuple(block.last_op.operands)
        or len(region.outputs) != 1
    ):
        return None
    cb = source_to_buffer(source, transpose_transfers=transpose)
    # Internal-only callback opcodes retain their original mixed-program owner.
    if any(command["opcode"] not in {"RES_PACK", "MATMUL_RESIDENT", "COMMIT", "EVICT"} for command in cb["commands"]):
        return None
    output = region.outputs[0]
    owner_index = next(index for index, operation in enumerate(operations) if output in operation.results)
    cb.setdefault("params", {}).update(
        {
            "frontend_entry_bindings": [f"arg{index}" for index in range(len(block.args))],
            "frontend_output_bindings": ["Y0"],
            "frontend_source_values": [
                {
                    "op_index": owner_index,
                    "result_index": tuple(operations[owner_index].results).index(output),
                    "tensor": "Y0",
                }
            ],
        }
    )
    return cb


def _mixed(source, work):
    from merlin.compiler.selection.knobs import knob

    from gemmini.lower.pipeline import compile_buffer
    from merlin.compiler.partition.callback_regions import DeviceArtifact
    from gemmini.adapter import (
        lower_whole_program,
        materialize_combined_llvm_dialect,
        whole_program_command_buffer,
    )
    from gemmini.patterns.regions import discover_regions, source_to_buffer

    transpose_transfers = (
        knob(
            "TRANSPOSE_TRANSFERS",
            default="off",
            values=("off", "on", "device_keys"),
            root=PACKAGE_ROOT,
        )
        != "off"
    )
    reuse_device_kernels = (
        knob("HOST_DEVICE_CODE_REUSE", default="off", values=("off", "on"), root=PACKAGE_ROOT) == "on"
    )
    scalar_window_reductions = (
        knob("HOST_WINDOW_REDUCTION", default="off", values=("off", "on"), root=PACKAGE_ROOT) == "on"
    )
    source_placement = None

    def select_regions(module):
        nonlocal source_placement
        from gemmini.patterns.placement import placement_report

        selected = tuple(discover_regions(module, transpose_transfers=transpose_transfers))
        # Capture the original SSA and exact selected groups before extraction
        # replaces them with device calls. Reparsed operations have different
        # identities and cannot establish source membership.
        source_placement = placement_report(module, selected, transpose_transfers=transpose_transfers)
        return selected

    def device(request):
        if len(request.output_types) > 1:
            from gemmini.patterns.frontend import lower_linalg

            cb = lower_linalg(request.source_text)
            inputs = cb["params"]["frontend_entry_bindings"]
            outputs = cb["params"]["frontend_output_bindings"]
            # This is an extracted device ABI, not the outer source entry.
            # The source router owns its call-site bindings and completion.
            for key in ("frontend_entry_bindings", "frontend_output_bindings", "frontend_source_values"):
                cb["params"].pop(key)
        else:
            cb = source_to_buffer(request.source_text, transpose_transfers=transpose_transfers)
            inputs = [f"arg{i}" for i in range(len(request.input_types))]
            outputs = ["Y0"]
        if len(inputs) != len(request.input_types) or len(outputs) != len(request.output_types):
            raise ValueError("device callback boundary arity differs from extracted source")
        cb.setdefault("params", {})["address_space_boundary"] = True
        cb["kernel_abi"] = {
            "kind": "whole_program",
            "args": [
                *[{"tensor": name, "access": "read"} for name in inputs],
                *[{"tensor": name, "access": "write"} for name in outputs],
            ],
            "outputs": list(outputs),
        }
        cb, artifact = compile_buffer(cb, symbol=request.symbol, target_output=request.workdir / "device.gemmini.mlir")
        path = request.workdir / "device.mlir"
        path.write_text(artifact)
        return DeviceArtifact(path, request.symbol, command_buffer=cb)

    result = lower_whole_program(
        source,
        work / "mixed",
        device,
        reuse_device_kernels=reuse_device_kernels,
        regions=select_regions,
        lower_options={"features": ["scalar_window_reductions"]} if scalar_window_reductions else None,
    )
    path = materialize_combined_llvm_dialect(result)
    cb = whole_program_command_buffer(result)
    cb.setdefault("params", {})["source_placement"] = source_placement
    from merlin.development.targetgen.oot_starterkit.plan import validate_mixed_program_plan

    check = validate_mixed_program_plan(
        source,
        cb,
        path.read_text(),
        schema_path=DATA_ROOT / "mixed_program_plan.schema.json",
        lowered_abi={"entry_symbol": "kernel_entry", "completion_symbol": "kernel_complete", "completion_asm": "fence"},
    )
    if not check["ok"]:
        raise ValueError("mixed source/emitted task preflight: " + "; ".join(check["findings"]))
    return cb, path.read_text()
