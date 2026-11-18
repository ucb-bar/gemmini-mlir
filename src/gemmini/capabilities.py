"""Gemmini capabilities over canonical Merlin Interface IR.

These declarations describe implemented target constraints. They do not discover
source regions, authorize numerical changes or establish hardware execution.
The historical linalg declaration remains explicitly named for compatibility.
"""

from __future__ import annotations

INTERFACE_PIPELINE = "gemmini.from-interface.v1"
INTERFACE_ARTIFACTS = (
    ("mlir", "typed-region"),
    ("llvm-dialect", "region"),
    ("json", "provider-record"),
)
NATIVE_ARTIFACTS = (
    ("c-source", "wrapper-input"),
    ("llvm-ir", "region"),
    ("object", "device"),
    ("json", "object-audit"),
    ("json", "native-compile-record"),
)


def describe():
    """Describe target implementations for already prepared Interface regions."""
    from merlin.compiler.backend.interface import SourcePattern

    return (
        SourcePattern(
            "gemmini.interface-dense.v1",
            ("interface.matmul",),
            INTERFACE_PIPELINE,
            1,
        ),
    )


def describe_compiler():
    from merlin.compiler.backend.interface import (
        CompilerDescription,
        ImplementationFamily,
        SourceDomain,
        TargetPipeline,
    )

    return CompilerDescription(
        provider="gemmini",
        source_domain=SourceDomain(
            ir="merlin.interface.v1",
            operations=("arith.constant", "interface.matmul", "interface.commit"),
            types=(
                "plain static rank-2 or equal-batch rank-3 i8 tensors",
                "i32 accumulator; raw i32 or saturated signed-i8 output",
                "immutable scalar/channel f32 readout constants consumed as explicit SSA parameters",
            ),
            constraints=(
                (
                    "ownership",
                    "Merlin matches upstream source, selects fusion and materializes complete Interface regions.",
                ),
                (
                    "numerics",
                    "Explicit signed i8 inputs, zero initialization, wrap i32 accumulation and dense row-major layout.",
                ),
                (
                    "commit",
                    "One raw i32 commit or explicit ordered-f32/integer-saturating i8 readout; sole complete function return.",
                ),
                (
                    "readout",
                    "Original ordered positive-f32 scales, optional immutable f32 channel bias, nearest-even rounding, signed-i8 clamp and optional ReLU; full-domain proof for every channel.",
                ),
                (
                    "unsupported_readout",
                    "Runtime qparams/bias, nonfinal channel axes, multiple post-bias scale stages, rank-3 bias/varying-channel readout and zero-point/rounding changes explicitly refuse.",
                ),
                (
                    "ports",
                    "Two original argument pointers and caller-owned output pointer; synthesized immutable i32 bias is a separately declared target constant argument.",
                ),
                (
                    "column_strategy",
                    "Varying per-channel scales reuse the existing compact one-column recompute strategy with no hidden host scratch.",
                ),
                ("resources", "Selected target profile constraints remain checked by target conversion."),
                (
                    "runtime",
                    "Compilation establishes no synchronous launch, CPU visibility or observed execution contract.",
                ),
            ),
        ),
        patterns=describe(),
        families=(
            ImplementationFamily(
                "gemmini.interface-dense-raw.v1",
                ("gemmini.interface-dense.v1",),
                INTERFACE_PIPELINE,
                (
                    (
                        "fusion",
                        "Merlin supplies the complete admitted matmul/raw-commit region.",
                    ),
                ),
            ),
            ImplementationFamily(
                "gemmini.interface-dense-readout.v1",
                ("gemmini.interface-dense.v1",),
                INTERFACE_PIPELINE,
                (
                    ("fusion", "Merlin proves the complete source readout and emits its explicit ordered arithmetic."),
                    (
                        "target",
                        "Target conversion proves the exact store/preload implementation for every channel over the stated accumulator domain, retaining original constant bytes and order.",
                    ),
                ),
            ),
        ),
        pipelines=(
            TargetPipeline(
                INTERFACE_PIPELINE,
                "merlin.interface.v1",
                "typed gemmini primitives with llvm control flow",
                INTERFACE_ARTIFACTS + NATIVE_ARTIFACTS,
                "logical_tensor_v1",
                (
                    "gemmini.conversion.from_interface.convert_interface",
                    "gemmini.conversion.typed._admit",
                    "gemmini.conversion.to_llvm.lower",
                    "gemmini.conversion.native.compile_module (only with explicit native tools)",
                ),
            ),
        ),
    )


def describe_legacy():
    """Return the exact existing source-pattern view used by discovery."""
    from merlin.compiler.backend.interface import SourcePattern

    return (
        SourcePattern(
            "gemmini.dense-and-readout.v1",
            ("linalg.generic", "linalg.matmul"),
            "gemmini.single-dense-typed.v1",
            2,
        ),
    )


def describe_legacy_compiler():
    """Describe actual pipeline boundaries without claiming broader support."""
    from merlin.compiler.backend.interface import (
        CompilerDescription,
        ImplementationFamily,
        SourceDomain,
        TargetPipeline,
    )

    pattern = "gemmini.dense-and-readout.v1"
    direct = "gemmini.single-dense-typed.v1"
    typed = "gemmini.primitive-typed.v1"
    return CompilerDescription(
        provider="gemmini",
        source_domain=SourceDomain(
            ir="mlir",
            operations=("linalg.generic", "linalg.matmul"),
            types=("signed-i8 operands", "i32 accumulator", "proved f32-to-i8 readout"),
            constraints=(
                ("proposal_scope", "Only implemented dense/raw and proved dense/readout source offers."),
                ("source_binding", "Offers bind the actual imported IR and every ordered live tensor port."),
                (
                    "direct_route",
                    "Logical/interface input becomes semantic Gemmini IR before target instruction lowering.",
                ),
                ("source_pass", "A complete proved zero-initialized signed-i8/i32 dense function; extra work refuses."),
                ("typed_route", "Explicit primitive Gemmini commands plus LLVM CFG; convenience/host ops refuse."),
                ("target_profile", "Preserved hardware profiles retain their existing resource and numerical limits."),
                ("runtime", "No admitted synchronous C-call completion/CPU-visibility contract."),
            ),
        ),
        patterns=describe_legacy(),
        families=(
            ImplementationFamily(
                "gemmini.dense.raw.v1",
                (pattern,),
                direct,
                (
                    ("contraction", "Exact admitted signed-i8 multiplication with i32 accumulation."),
                    ("boundary", "Complete admitted single-block region and all live tensor ports."),
                ),
            ),
            ImplementationFamily(
                "gemmini.dense.requant.v1",
                (pattern,),
                direct,
                (
                    (
                        "numerics",
                        "Existing readout proof preserves source scaling, rounding, clamp and activation order.",
                    ),
                    ("bias", "Bias domain and order must satisfy the existing matched numerical proof."),
                    ("live_values", "Every external use remains a live output; no hidden observer may be erased."),
                    ("materialization", "Existing complete-region matcher and selected recipe must both accept."),
                ),
            ),
        ),
        pipelines=(
            TargetPipeline(
                direct,
                "mlir",
                "semantic gemmini operations with llvm control flow",
                (
                    ("mlir", "typed-region"),
                    ("llvm-dialect", "region"),
                    ("json", "command-plan"),
                    ("json", "provider-record"),
                ),
                "logical_tensor_v1",
                (
                    "gemmini.pipelines._single_device_region",
                    "gemmini.lower.pipeline.compile_buffer",
                    "gemmini.emit.context.EmissionContext.finish",
                    "gemmini.conversion.to_llvm.lower",
                ),
            ),
            TargetPipeline(
                "gemmini.from-source.v1",
                "mlir",
                "typed gemmini primitives with source-bound pointer ABI",
                (
                    ("mlir", "typed-region"),
                    ("llvm-dialect", "region"),
                    ("json", "provider-record"),
                    ("llvm-ir", "region"),
                    ("object", "device"),
                    ("json", "object-audit"),
                    ("json", "native-compile-record"),
                ),
                "source argument pointers followed by output pointer; original function symbol",
                (
                    "gemmini.conversion.from_source.convert_source",
                    "gemmini.conversion.typed._admit",
                    "gemmini.conversion.to_llvm.lower",
                ),
            ),
            TargetPipeline(
                typed,
                "mlir",
                "typed gemmini primitives with llvm control flow",
                (
                    ("mlir", "typed-region"),
                    ("llvm-dialect", "region"),
                    ("json", "provider-record"),
                    ("llvm-ir", "region"),
                    ("object", "device"),
                    ("json", "object-audit"),
                    ("json", "native-compile-record"),
                ),
                "source-declared LLVM function signatures",
                (
                    "gemmini.conversion.typed._admit",
                    "gemmini.conversion.to_llvm.lower",
                    "gemmini.conversion.native.compile_module (only with explicit native tools)",
                ),
            ),
        ),
    )
