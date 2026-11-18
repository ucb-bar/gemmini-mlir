"""Exact target admission of canonical static readout parameters.

Original f32 constants and their order remain source meaning. Integer preload
bias and store scales are implementation choices accepted only by the existing
complete-domain transition proofs. This owner constructs no target IR.
"""

from __future__ import annotations

from dataclasses import dataclass

from merlin.compiler.ir.readout import readout_parameters, scale_bits
from merlin.compiler.lower.quant.requantization import prove_scale, synthesize_bias


@dataclass(frozen=True)
class ReadoutPlan:
    output_dtype: str
    scales: tuple[float, ...]
    relu: bool
    integer_bias: tuple[int, ...] | None
    bias_parameter: int | None
    proof: dict | None

    @property
    def per_channel(self):
        return len({scale_bits(value) for value in self.scales}) > 1

    def shape_options(self):
        if self.output_dtype == "i32":
            return {}
        return {
            "output_dtype": "i8",
            "scale": self.scales[0],
            "relu": self.relu,
            "wide_store": True,
            "bias": self.integer_bias is not None,
        }


def _channel(step, channel):
    return step.values[0] if len(step.values) == 1 else step.values[channel]


def admit_readout(commit, dimensions):
    """Prove every original channel, preserving scale/add/scale ordering."""
    parameters = tuple(commit.readout_params)
    if commit.output_dtype.data == "i32":
        if commit.readout is not None or tuple(commit.epilogue) or parameters:
            raise ValueError("raw i32 commit cannot silently apply readout parameters")
        return ReadoutPlan("i32", (1.0,), False, None, None, None)
    if commit.readout is None:
        raise ValueError("i8 commit requires explicit readout arithmetic")
    spec = readout_parameters(commit.readout, parameters, output_shape=tuple(commit.out.type.get_shape()))
    bound = dimensions.k * 128 * 128
    low, high = max(-(1 << 31), -bound), min((1 << 31) - 1, bound)
    if spec.kind == "integer_saturate":
        return ReadoutPlan(
            "i8",
            (1.0,),
            False,
            None,
            None,
            {
                "kind": spec.kind,
                "scale": 1.0,
                "accumulator_min": low,
                "accumulator_max": high,
                "proof": "binary32 exact on signed-i8 interval and monotone outside saturation boundaries",
                "max_output_lsb_error": 0,
            },
        )
    if spec.kind != "ordered_f32":
        raise ValueError("target has no implementation of this readout arithmetic")
    if spec.channels not in (None, dimensions.n):
        raise ValueError("readout channel count differs from the actual output dimension")
    if any(step.kind not in {"scale", "bias"} or len(step.values) not in (1, dimensions.n) for step in spec.steps):
        raise ValueError("readout needs ordered scalar or exact output-channel constants")
    bias_steps = [index for index, step in enumerate(spec.steps) if step.kind == "bias"]
    if len(bias_steps) > 1:
        raise ValueError("target integer-preload proof implements at most one original f32 bias addition")
    split = bias_steps[0] if bias_steps else len(spec.steps)
    before, after = spec.steps[:split], spec.steps[split + 1 :] if bias_steps else ()
    bias = spec.steps[split] if bias_steps else None
    if bias is not None and len(after) > 1:
        raise ValueError("integer-preload proof does not reassociate multiple scales after an f32 bias")
    groups = {}
    for channel in range(dimensions.n):
        chain = tuple(_channel(step, channel) for step in before)
        suffix = tuple(_channel(step, channel) for step in after)
        groups.setdefault((chain, suffix), []).append(channel)
    scales = [None] * dimensions.n
    integer_bias = [None] * dimensions.n if bias is not None else None
    proofs = []
    for (chain, suffix), channels in groups.items():
        if bias is None:
            proof = prove_scale(chain, low, high, spec.relu)
        else:
            values = [_channel(bias, channel) for channel in channels]
            # Multiplication by one leaves the initial f32 conversion unchanged.
            proof = synthesize_bias(chain or (1.0,), values, suffix[0] if suffix else 1.0, low, high, spec.relu)
            if proof["accepted_channels"] != len(channels):
                raise ValueError(
                    "integer bias cannot preserve every original channel over the complete accumulator domain"
                )
            proof = {**proof, "source_bias_bits": [scale_bits(value) for value in values]}
        for index, channel in enumerate(channels):
            scales[channel] = proof["scale"]
            if integer_bias is not None:
                integer_bias[channel] = proof["integer_bias"][index]
        proofs.append({"channels": channels, "proof": proof})
    parameter_sizes = {step.parameter: len(step.values) * 4 for step in spec.steps if step.parameter is not None}
    proof_record = {
        "kind": spec.kind,
        "axis": spec.axis,
        "channels": dimensions.n,
        "steps": [
            {
                "kind": step.kind,
                "parameter": step.parameter,
                "shape": list(step.shape),
                "source_f32_bits": [scale_bits(value) for value in step.values],
            }
            for step in spec.steps
        ],
        "channel_proofs": proofs,
        "store_scales": list(scales),
        "integer_bias": list(integer_bias) if integer_bias is not None else None,
        "source_bias_parameter": bias.parameter if bias is not None else None,
        "accumulator_min": low,
        "accumulator_max": high,
        "rounding": "nearest_even",
        "output_min": 0 if spec.relu else -128,
        "output_max": 127,
        "integer_bias_bytes": dimensions.n * 4 if integer_bias is not None else 0,
        "source_parameter_bytes": sum(parameter_sizes.values()),
        "source_parameters_consumed": sorted(parameter_sizes),
        "scope": "exact static readout implementation only; target execution and memory qualification remain separate",
    }
    return ReadoutPlan(
        "i8",
        tuple(scales),
        spec.relu,
        tuple(integer_bias) if integer_bias is not None else None,
        bias.parameter if bias is not None else None,
        proof_record,
    )
