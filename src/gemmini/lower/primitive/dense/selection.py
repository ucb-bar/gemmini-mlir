"""Target-specific dense schedule selection from admitted logical dimensions.

This owner imports target resources, cost estimates and typed shape choices.
It does not parse source programs or choose upstream regions and fusion.
"""

from __future__ import annotations

from dataclasses import replace

from merlin.compiler.lower.quant.requantization import IntegerGemm
from gemmini.lower.primitive.dense.kernel import Shape, _ceil_div
from gemmini.lower.primitive.dense.tuning import estimate, tune
from gemmini.lower.primitive import resources as F


def choose_shape(dims: IntegerGemm, *, large_n: bool = False, prefetch_b: bool = False) -> Shape:
    """One shape-based schedule rule shared by selected and model-wide compilation."""
    shape, _ = tune(Shape(dims.m, dims.n, dims.k, output_dtype="i32"))
    shape = replace(shape, reuse_b=shape.bm > 1)
    if _ceil_div(dims.m, F.DIM) > shape.bm:
        try:
            candidate = replace(shape, cache_b=True)
            candidate.validate()
            shape = candidate
        except ValueError:
            pass
    for flag, eligible in (("wide_a", dims.k in (32, 48, 64)), ("wide_b", dims.n in (32, 48, 64))):
        if eligible:
            try:
                candidate = replace(shape, **{flag: True})
                candidate.validate()
                shape = candidate
            except ValueError:
                pass
    # The existing policy caches A across four N blocks. The opt-in large-N
    # policy also considers two blocks, gated by exact resource/command counts.
    # A short M tile reused across multiple N blocks is worth keeping in
    # scratchpad. A single-block case would pay the preload without saving any
    # A traffic; the GSIM-checked M8 multi-block case reduced kernel cycles.
    if large_n and dims.m <= F.DIM and dims.n > 4 * F.DIM:
        shape = replace(shape, wide_b=True)
    ntiles = _ceil_div(dims.n, F.DIM)
    repeated_n = _ceil_div(ntiles, shape.bn) >= 2 if large_n else ntiles >= 4 * shape.bn
    # A single-row panel can also benefit from moving all A loads before the
    # contraction, even if N fits one panel and the command count ties. This
    # opt-in case is hardware-screened at the captured classifier tail; other
    # shapes still require full model validation before performance promotion.
    single_row_resident = large_n and dims.m == 1 and dims.n > 4 * F.DIM
    if dims.m <= F.DIM and (repeated_n or single_row_resident):
        try:
            candidate = replace(shape, cache_a=True)
            candidate_commands = estimate(candidate)["primitive_command_count"]
            previous_commands = estimate(shape)["primitive_command_count"]
            if candidate_commands < previous_commands or (
                single_row_resident and candidate_commands == previous_commands
            ):
                shape = candidate
        except ValueError:
            pass
    shape.validate()
    if prefetch_b and shape.cache_a:
        candidate = replace(shape, prefetch_b=True)
        try:
            candidate.validate()
            shape = candidate
        except ValueError:
            pass
    return shape
