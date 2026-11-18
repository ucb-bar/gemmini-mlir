"""Compile explicit typed Gemmini commands with ordinary LLVM control flow.

The source scheduler and explicit typed input share conversion.to_llvm.
Native object emission requires explicit LLVM tools. Compilation alone does
not establish numerical or hardware qualification.
"""

from __future__ import annotations

import hashlib
import json
from io import StringIO
from pathlib import Path

from xdsl.dialects.builtin import ModuleOp

from gemmini import dialect as G
from gemmini.lower.primitive import encoding, resources
from gemmini.conversion.native import compile_module
from gemmini.conversion.to_llvm import lower

LINEAGE = "9e30aa0f15f6985539697c71d92294fde1846372"
_PRIMITIVES = (
    G.FlushOp,
    G.ConfigExOp,
    G.ConfigLdOp,
    G.ConfigStOp,
    G.MvinOp,
    G.MvoutOp,
    G.PreloadOp,
    G.ComputeOp,
    G.FenceOp,
)


def _text(module):
    """Print generic target IR with the shared bit-preserving dense printer."""
    from merlin.compiler.ir.xdsl_io import DenseFloatPrinter

    stream = StringIO()
    DenseFloatPrinter(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue()


def _admit(module: ModuleOp) -> None:
    module.verify()
    found = False
    for operation in module.walk():
        if operation.name.startswith("gemmini."):
            if type(operation) not in _PRIMITIVES:
                raise ValueError(f"typed primitive route has no device lowering for {operation.name}")
            found = True
        elif operation.name != "builtin.module" and not operation.name.startswith("llvm."):
            raise ValueError(f"typed primitive route requires LLVM control flow, found {operation.name}")
    if not found:
        raise ValueError("typed primitive source contains no Gemmini commands")


def compile_typed(
    source: str | ModuleOp, *, output: str | Path, llvm_bin: str | Path | None = None, publish: bool = True
):
    """Return Merlin artifacts for the exact typed source, optionally including an object.

    Function signatures in the source remain the device ABI. This operation does
    not invent a whole-model wrapper, memory placement or completion protocol.
    A final linked ELF needs a fresh zero-FSM audit after its runtime is linked.
    The ordinary Interface service leaves publication to Merlin until its full
    artifact roster and source identity have been admitted.
    """
    from merlin.compiler.backend.interface import Artifact, Compilation

    if isinstance(source, ModuleOp):
        module = source.clone()
    else:
        from gemmini.frontend.input import parse_module

        module = parse_module(source)
    _admit(module)
    original = _text(module) + "\n"
    source_text = source if isinstance(source, str) else original
    directory = Path(output).absolute()
    directory.mkdir(parents=True, exist_ok=False)
    if llvm_bin is None:
        target_path = directory / "kernel.gemmini.mlir"
        target_path.write_text(original, encoding="utf-8")
        lowered = lower(module.clone())
        llvm_path = directory / "kernel.llvm.mlir"
        llvm_path.write_text(_text(lowered) + "\n", encoding="utf-8")
        paths = ((target_path, "mlir", "typed-region"), (llvm_path, "llvm-dialect", "region"))
        native = None
    else:
        native = compile_module(module.clone(), Path(llvm_bin), directory)
        paths = (
            (directory / "kernel.gemmini.mlir", "mlir", "typed-region"),
            (directory / "kernel.llvm.mlir", "llvm-dialect", "region"),
            (directory / "kernel.ll", "llvm-ir", "region"),
            (directory / "kernel.o", "object", "device"),
            (directory / "object_nofsm_audit.json", "json", "object-audit"),
            (directory / "device_compile.json", "json", "native-compile-record"),
        )
    metadata = {
        "pipeline": "gemmini.primitive-typed.v1",
        "lineage": LINEAGE,
        "source_form": "typed Gemmini primitives with LLVM CFG",
        "canonical_ir_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "abi": "source-declared LLVM function signatures",
        "profile_sources": {
            name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for name, module in (("encoding", encoding), ("resources", resources))
        },
        "native": native,
        "execution": "not_run",
        "qualification": "not_established",
    }
    record = directory / "primitive.json"
    record.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result = Compilation(
        directory=directory,
        backend="gemmini",
        source_sha256=hashlib.sha256(source_text.encode()).hexdigest(),
        artifacts=tuple(Artifact.from_file(path, kind=kind, role=role) for path, kind, role in paths)
        + (Artifact.from_file(record, kind="json", role="provider-record"),),
        metadata=metadata,
    )
    if publish:
        result.write()
    return result
