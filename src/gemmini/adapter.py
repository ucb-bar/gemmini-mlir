"""Gemmini ABI and policy hooks for Merlin's shared host/device compilation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
from gemmini.machine.isa import PACKAGE_ROOT
from merlin.compiler.partition.callback_regions import (
    DeviceArtifact,
    DeviceRegion,
    DeviceRequest,
    WholeProgramError,
    WholeProgramResult,
)


def _selected_host_optimization(selection: str | None) -> str:
    from merlin.compiler.selection.knobs import knob

    values = ("baseline", "scalar_loops", "bounded_rne", "bounded_rne_fused")
    if selection is None:
        selection = knob("HOST_OPTIMIZATIONS", default="baseline", values=values, root=PACKAGE_ROOT)
    if selection not in values:
        raise WholeProgramError("unknown selected scalar host optimization")
    return selection


def dense_regions(module) -> tuple[DeviceRegion, ...]:
    """Discover exact i8*i8->i32 regions, refusing unsupported integer contractions.

    Floating contractions remain explicit hardware-unsupported host seams. No
    integer contraction is sent to the CPU because its adapter is incomplete.
    """
    from xdsl.ir import Operation

    from merlin.compiler.frontend.patterns.linalg_patterns import recognize_signed_i8_i32_matmul
    from merlin.compiler.ir.contraction_shapes import observe_contractions, zero_initialised

    regions = []
    for op, shape in observe_contractions(module):
        if shape.dtypes and all(t.startswith(("f", "bf")) for t in shape.dtypes):
            continue
        if shape.dtypes != ("i8", "i8", "i32") or len(shape.parallel) != 2 or len(shape.reduction) != 1:
            raise WholeProgramError(f"integer contraction needs target lowering: {shape}")
        if op.name != "linalg.generic":
            raise WholeProgramError(f"integer contraction requires a proved scalar-body recognizer: {op.name}")
        try:
            lhs, rhs, init = recognize_signed_i8_i32_matmul(op)
        except ValueError as exc:
            raise WholeProgramError(f"integer contraction body is unsupported: {exc}") from exc
        if not zero_initialised(op):
            raise WholeProgramError("integer contraction needs accumulator preload for its live initializer")
        # Include the source initializer rather than changing it into an assumed zero.
        dependencies = []
        seen = set()

        def collect(value):
            owner = value.owner
            if not isinstance(owner, Operation) or owner.name not in (
                "arith.constant",
                "tensor.empty",
                "tensor.splat",
                "linalg.fill",
            ):
                raise WholeProgramError("contraction initializer has unsupported source dependencies")
            if owner in seen:
                return
            for operand in owner.operands:
                collect(operand)
            seen.add(owner)
            dependencies.append(owner)

        collect(init)
        operations = dependencies + [op]
        output = op.results[0]
        users = list(output.uses)
        if len(users) == 1:
            from gemmini.patterns.frontend import _saturating_cast

            narrowing = users[0].operation
            if _saturating_cast(narrowing) is output:
                # Constants captured by the scalar region belong to this exact
                # source group, including the signed saturation bounds.
                local = set(narrowing.walk())
                for nested in narrowing.walk():
                    for operand in nested.operands:
                        owner = operand.owner
                        if (
                            isinstance(owner, Operation)
                            and owner not in local
                            and owner not in operations
                            and owner.name == "arith.constant"
                        ):
                            operations.insert(-1, owner)
                operations.append(narrowing)
                output = narrowing.results[0]
        regions.append(DeviceRegion(tuple(operations), (lhs, rhs), (output,)))
    return tuple(regions)


def _selected_install():
    import os

    return Path(os.environ.get("MERLIN_MLIR_INSTALL", str(PACKAGE_ROOT.parents[1] / "install")))


def lower_whole_program(
    source_text,
    workdir,
    compile_device,
    *,
    regions=None,
    retain_llvm_dialect=True,
    host_driver="stock-cli",
    lower_options=None,
    host_optimization=None,
    reuse_device_kernels=False,
):
    from merlin.compiler.build.host_regions import lower_whole_program as lower
    from merlin.compiler.lower.device.device_shim import emit_logical_translation_unit
    from gemmini.patterns.regions import discover_regions

    def emit_shim(shims, *, kernel_symbol_for):
        return emit_logical_translation_unit("gemmini", shims, kernel_symbol_for=kernel_symbol_for)

    return lower(
        source_text,
        workdir,
        compile_device,
        regions=discover_regions if regions is None else regions,
        retain_llvm_dialect=retain_llvm_dialect,
        host_driver=host_driver,
        lower_options=lower_options,
        host_optimization=_selected_host_optimization(host_optimization),
        reuse_device_kernels=reuse_device_kernels,
        emit_device_shim=emit_shim,
        mlir_install=_selected_install(),
        report_metadata={"host_policy": "Merlin shared host codegen; floating contractions are hardware unsupported"},
    )


def _prepare_linked(text, symbol):
    completion = 'define void @kernel_complete() {\n  call void asm sideeffect "fence", "~{memory}"()\n  ret void\n}'
    return text + completion + "\n", (symbol, "kernel_complete")


def _finish_imported(module, symbol, stats):
    from xdsl.dialects import llvm
    from xdsl.dialects.builtin import IntegerAttr

    completion_symbol = "kernel_complete"
    completion_asm = "fence"
    functions = [op for op in module.body.block.ops if op.name == "llvm.func" and op.body.blocks]
    if {fn.sym_name.data for fn in functions} != {symbol, completion_symbol}:
        raise WholeProgramError("whole-program inlining left unselected executable helpers")
    # Native LLVM import spells a void inline asm as one !llvm.void result.
    # The public completion ABI requires the equivalent zero-result spelling.
    completion_function = next(fn for fn in functions if fn.sym_name.data == completion_symbol)
    completion_block = completion_function.body.blocks[0]
    old_asm = next(op for op in completion_block.ops if op.name == "llvm.inline_asm")
    completion_block.insert_op_before(llvm.InlineAsmOp(completion_asm, "~{memory}", [], has_side_effects=True), old_asm)
    completion_block.erase_op(old_asm)
    selected_function = next(fn for fn in functions if fn.sym_name.data == symbol)
    # A trap cannot return. Use a return as its unreachable continuation so
    # the public CFG index can represent this terminal error path; the trap
    # itself and every runtime boundary check remain executable and unchanged.
    for block in selected_function.body.blocks:
        terminal = block.last_op
        if terminal is not None and terminal.name == "llvm.unreachable":
            if terminal.prev_op is None or (
                terminal.prev_op.name != "llvm.intr.trap"
                and getattr(terminal.prev_op.attributes.get("op_name__"), "data", None) != "llvm.intr.trap"
            ):
                raise WholeProgramError("unsupported non-trap unreachable host continuation")
            block.insert_op_before(llvm.ReturnOp(), terminal)
            block.erase_op(terminal)
    task_operations = [op for op in selected_function.walk() if op is not selected_function]
    stats["adapter_lowered_abi"] = dict(
        entry_symbol=symbol, completion_symbol=completion_symbol, completion_asm=completion_asm
    )
    for operation in module.walk():
        # LLVM import carries optional optimization metadata that the public
        # xDSL LLVM verifier does not model. Dropping alias hints is conservative.
        for metadata in ("alias_scopes", "noalias_scopes", "tbaa", "access_groups"):
            operation.properties.pop(metadata, None)
    for operation in task_operations:
        operation.attributes["merlin.global_task"] = IntegerAttr(0, 64)
    stats["adapter_schedule_instruction_count"] = len(task_operations)


def materialize_combined_llvm_dialect(
    result: WholeProgramResult,
    output: str | Path | None = None,
    *,
    symbol: str = "kernel_entry",
    cflags: Sequence[str] = ("--target=riscv64-unknown-elf", "-march=rv64gc", "-mabi=lp64d"),
    host_optimization: str | None = None,
    select_host_optimization=None,
) -> Path:
    """Bind the target task ABI while Merlin materializes the LLVM bundle."""
    from merlin.compiler.build.llvm_bundle import materialize_llvm_bundle

    policy = _selected_host_optimization if select_host_optimization is None else select_host_optimization
    return materialize_llvm_bundle(
        result,
        output,
        symbol=symbol,
        cflags=cflags,
        host_optimization=host_optimization,
        select_host_optimization=policy,
        mlir_install=_selected_install(),
        prepare_linked_module=_prepare_linked,
        finalize_imported_module=_finish_imported,
    )


def whole_program_command_buffer(result):
    from pathlib import Path

    from merlin.development.targetgen.oot_starterkit.plan import source_operation_inventory

    inventory = source_operation_inventory(Path(result.stats["adapter_original_source"]).read_bytes())
    from merlin.compiler.partition.callback_regions import whole_program_command_buffer as describe

    return describe(result, target="gemmini", backend="shared_host_target_callbacks", source_inventory=inventory)
