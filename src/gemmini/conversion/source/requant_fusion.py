"""Exact scalar requantization proof and primitive GEMM/store fusion.

Positive f32 scaling, nearest-even rounding and saturation are monotone. Comparing
all 255 integer output transition points proves equivalence for the entire i32
accumulator range, without sampling or reassociating unproved float arithmetic.

Source conversion adapter: use the recognized source semantics to select the preserved gemmini.lower.primitive kernel builders. This is separate from the direct paper route in gemmini.pipelines.
"""

from dataclasses import dataclass, replace
from xdsl.ir import Operation
from gemmini.lower.primitive.dense.selection import choose_shape
from merlin.compiler.lower.quant.requantization import (
    f32,
    quantized as quantized,
    prove_scale as prove_scale,
    prove_scale_bound as prove_scale_bound,
    synthesize_store_scale as synthesize_store_scale,
    synthesize_bias as synthesize_bias,
)


def _constant(value):
    op = value.owner
    if not isinstance(op, Operation) or op.name != "arith.constant" or str(value.type) != "f32":
        raise ValueError("epilogue needs uniform f32 constants")
    attr = op.properties.get("value", op.attributes.get("value"))
    data = getattr(getattr(attr, "value", None), "data", None)
    if data is None:
        raise ValueError("not a scalar float constant")
    return f32(data)


@dataclass
class FusedRequant:
    contraction: Operation
    epilogue: Operation
    shape: object
    proof: dict
    integer_bias: list[int] | None = None


def match(epilogue):
    """Adapt the shared source/numerical match to the retained target schedule.

    This compatibility route keeps its original uniform-scale, rank-two ABI.
    Source recognition and complete-domain readout proofs have one Merlin owner.
    """
    from merlin.compiler.lower.quant.requantization import match as match_readout

    if epilogue.name != "linalg.generic" or len(epilogue.operands) not in (2, 3):
        raise ValueError("expected the legacy uniform readout with optional channel bias")
    selected = match_readout(epilogue)
    if (selected.integer_bias is not None) != (len(epilogue.operands) == 3):
        raise ValueError("legacy readout requires its optional input to be the immutable channel bias")
    shape = replace(
        choose_shape(selected.dimensions),
        output_dtype="i8",
        scale=selected.proof["scale"],
        relu=selected.relu,
        wide_store=True,
        bias=selected.integer_bias is not None,
    )
    shape.validate()
    return FusedRequant(selected.contraction, selected.epilogue, shape, selected.proof, selected.integer_bias)


def compile_selected(source_path, llvm_bin, workdir):
    """Compile a proven pointwise epilogue; publish the required integer-bias table."""
    from dataclasses import asdict
    import hashlib, json
    from pathlib import Path
    from gemmini.frontend.input import parse_module
    from gemmini.conversion.native import compile_module
    from gemmini.lower.primitive.dense.kernel import GoldenGemm

    source = Path(source_path).read_text()
    module = parse_module(source)
    selected = []
    for op in module.walk():
        if op.name != "linalg.generic":
            continue
        try:
            selected.append(match(op))
        except ValueError:
            pass
    if len(selected) != 1:
        raise ValueError(f"expected one provable requantized GEMM, got {len(selected)}")
    fused = selected[0]
    receipt = compile_module(GoldenGemm(fused.shape).build(), Path(llvm_bin), Path(workdir))
    result = dict(
        schema="gemmini_proven_requant_v1",
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        shape=asdict(fused.shape),
        proof=fused.proof,
        integer_bias=fused.integer_bias,
        compilation=receipt,
        abi="A,B,C,i32_bias" if fused.integer_bias is not None else "A,B,C",
        scope="Selected scalar epilogue proof and primitive kernel. Caller must bind published integer bias table, not original float bias.",
    )
    (Path(workdir) / "upstream_requant_binding.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
