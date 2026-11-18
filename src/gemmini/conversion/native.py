"""Native artifact construction from verified Gemmini IR.

The target dialect is the source artifact.  Compilation verifies it, lowers
primitive commands to LLVM/RoCC, translates to LLVM IR, and assembles a RISC-V
object.  A linked program must be audited again after runtime libraries enter.

Target instruction conversion is owned by gemmini.conversion.to_llvm. The optional builder CLI lives in examples/native.py; artifact construction imports no example kernel implementations.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from gemmini.conversion.to_llvm import lower
from gemmini.emit.audit import audit_elf


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_module(module, llvm_bin: Path, workdir: Path) -> dict:
    """Compile one verified target module and return hashes plus object audit."""
    workdir.mkdir(parents=True, exist_ok=True)
    target_ir = workdir / "kernel.gemmini.mlir"
    llvm_mlir = workdir / "kernel.llvm.mlir"
    llvm_ir = workdir / "kernel.ll"
    obj = workdir / "kernel.o"
    target_ir.write_text(str(module) + "\n")
    llvm_mlir.write_text(str(lower(module)) + "\n")
    llvm_bin = llvm_bin.resolve(strict=True)
    commands = [
        [str(llvm_bin / "mlir-translate"), "--mlir-to-llvmir", str(llvm_mlir), "-o", str(llvm_ir)],
        [
            str(llvm_bin / "clang"),
            "--target=riscv64-unknown-elf",
            "-march=rv64gc",
            "-mabi=lp64d",
            "-mcmodel=medany",
            "-O2",
            "-c",
            str(llvm_ir),
            "-o",
            str(obj),
        ],
    ]
    for command in commands:
        subprocess.run(command, check=True, capture_output=True, text=True)
    object_audit = audit_elf(obj.read_bytes())
    (workdir / "object_nofsm_audit.json").write_text(json.dumps(object_audit, indent=2) + "\n")
    if object_audit["status"] != "pass":
        raise ValueError("device object contains a forbidden Gemmini command")
    receipt = {
        "schema": "gemmini_golden_device_compile_v1",
        "target_ir_sha256": _sha(target_ir),
        "llvm_mlir_sha256": _sha(llvm_mlir),
        "llvm_ir_sha256": _sha(llvm_ir),
        "object_sha256": _sha(obj),
        "object_nofsm_status": object_audit["status"],
        "compiler_sha256": {
            "mlir-translate": _sha(llvm_bin / "mlir-translate"),
            "clang": _sha(llvm_bin / "clang"),
        },
        "compiler_argv": commands,
    }
    (workdir / "device_compile.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
