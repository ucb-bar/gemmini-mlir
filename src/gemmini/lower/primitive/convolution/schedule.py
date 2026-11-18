"""Explicit, recorded direct-convolution schedule selection.

Source binding proves the NHWC/HWIO contract before this policy runs. The
optional spatial schedule changes command ordering only. Shape and accumulator
capacity select eligibility; model names and region names are never consulted.
"""

from dataclasses import replace
from gemmini.lower.primitive.convolution.kernel import GoldenConv
from gemmini.lower.primitive.convolution.flat import (
    GoldenFlatConv,
    eligible,
    choose_band_rows,
    spatial_runs,
    padding_segments,
)
from gemmini.lower.primitive.dense.kernel import _ceil_div
from gemmini.lower.primitive import resources as F


def _resident_stripe_choice(control):
    """Compare an admitted residency family using explicit issue/traffic costs.

    The score serializes padded DIM geometry and requested bytes at the declared
    16-byte DMA width. It is a search estimate, not a hardware timing claim;
    caches, shorter execute waves and DMA/execute overlap require measurement.
    """
    from gemmini.lower.primitive.convolution.resident_stripes import GoldenResidentStripeConv, command_counts
    from gemmini.lower.primitive.convolution.flat import command_counts as flat_counts

    s = control.conv
    decision = dict(
        applied=False, cost_unit="padded_DIM_issue_plus_requested_16B_transfer_estimate", timing_claim=False
    )
    if s.w + 2 <= F.DIM:
        decision["refusal"] = "narrow spatial planes retain their existing schedule family"
        return control, decision
    try:
        candidate = GoldenResidentStripeConv(s)
    except ValueError as failure:
        decision["refusal"] = str(failure)
        return control, decision
    counts = flat_counts(s, wide_a=control.wide_a, band_rows=control.band_rows, virtual_padding=control.virtual_padding)
    nonzero_rows = 0
    for start in range(0, s.oh, control.band_rows):
        for _, _, y, x, rows in spatial_runs(s, min(control.band_rows, s.oh - start)):
            for kh in range(3):
                for kw in range(3):
                    nonzero_rows += sum(n for _, n, zero in padding_segments(s, start + y, x, rows, kh, kw) if not zero)
    channel_blocks = _ceil_div(_ceil_div(s.cout, F.DIM), s.bn)
    output_bytes = s.oh * s.ow * s.cout * (4 if s.output_dtype == "i32" else 1)
    control_bytes = nonzero_rows * s.cin * channel_blocks + counts["weight_bytes"] + output_bytes
    new_counts = command_counts(s)
    candidate_bytes = new_counts["activation_dram_bytes"] + new_counts["weight_dram_bytes"] + output_bytes

    def score(padded, requested):
        return padded + _ceil_div(requested, 16)

    decision.update(
        control=dict(
            padded_issue=counts["padded_array_issue_cycles"],
            requested_bytes=control_bytes,
            score=score(counts["padded_array_issue_cycles"], control_bytes),
        ),
        candidate=dict(
            padded_issue=new_counts["padded_array_issue_cycles"],
            requested_bytes=candidate_bytes,
            score=score(new_counts["padded_array_issue_cycles"], candidate_bytes),
        ),
        counts=new_counts,
    )
    decision["applied"] = decision["candidate"]["score"] < decision["control"]["score"]
    decision["refusal"] = None if decision["applied"] else "admitted residency does not lower issue/traffic estimate"
    return (candidate if decision["applied"] else control), decision


def source_stride_resource_layout(shape, *, row_residue=False):
    """Choose a legal panel while preserving every source/numeric shape field.

    Keep the supplied panel when it fits. Otherwise bound panels by complete
    input/weight extents and accumulator row groups, then minimize the actual
    wide-panel transfer command count. This is legality/command ranking only.
    """
    from gemmini.lower.primitive.convolution.resident import GoldenResidentConv

    shape.validate()
    if shape.stride != 2 or shape.explicit_halo or shape.ow > F.DIM or shape.cin % F.DIM:
        raise ValueError("source stride layout needs unpadded stride2, output width<=DIM and aligned Cin")
    if type(row_residue) is not bool:
        raise ValueError("source stride row residue selection must be boolean")
    pitch = _ceil_div(shape.w + 2, shape.stride) * shape.stride if row_residue else shape.w + 2
    height = _ceil_div(shape.h + 2, shape.stride) * shape.stride if row_residue else shape.h + 2
    output_pitch = pitch // shape.stride if row_residue else pitch
    input_rows = (shape.cin // F.DIM) * height * pitch
    base = _ceil_div(input_rows, F.DIM) * F.DIM
    rows = min(shape.oh, 1 + (F.DIM - shape.ow) // output_pitch)
    row_tiles = _ceil_div(shape.oh, rows)
    max_bn = min(
        shape.bn, _ceil_div(shape.cout, F.DIM), F.ACC_ROWS // (row_tiles * F.DIM), (F.SPAD_ROWS - base) // F.DIM
    )
    if max_bn < 1:
        raise ValueError("source stride layout has no complete input/weight/accumulator placement")
    nt = _ceil_div(shape.cout, F.DIM)

    def transfers(bn):
        wide_panels = sum(_ceil_div(min(bn, nt - n), 4) for n in range(0, nt, bn))
        return 9 * (shape.cin // F.DIM) * wide_panels + shape.oh * (wide_panels if shape.output_dtype == "i8" else nt)

    bn = shape.bn if shape.bn <= max_bn else min(range(1, max_bn + 1), key=lambda n: (transfers(n), -n))
    candidate = GoldenResidentConv(
        replace(shape, bn=bn), rows_per_tile=rows, source_stride=True, weight_base=base, row_residue=row_residue
    )
    decision = dict(
        input_rows=input_rows,
        weight_base=base,
        row_groups=row_tiles,
        max_resource_bn=max_bn,
        control_bn=shape.bn,
        selected_bn=bn,
        panel_retile=bn != shape.bn,
        weight_rows=bn * F.DIM,
        accumulator_rows=row_tiles * bn * F.DIM,
        row_residue=row_residue,
        input_pitch=pitch,
        output_pitch=output_pitch,
        weight_and_output_transfer_commands=transfers(bn),
        rank="retain legal panel; otherwise minimum wide transfer commands then largest legal panel",
        timing_claim=False,
    )
    return candidate, decision


def choose_source_stride_resident(control, *, row_residue=False):
    """Rank one admitted source-stride layout by issue and requested traffic.

    This serialized score ranks schedules. It does not predict DMA/execute
    overlap, cache behavior, command dispatch or whole-model timing.
    """
    if type(row_residue) is not bool:
        raise ValueError("source stride row residue selection must be boolean")
    decision = dict(
        applied=False, timing_claim=False, cost_unit="padded_DIM_issue_plus_requested_16B_transfer_estimate"
    )
    if not isinstance(control, GoldenFlatConv) or not control.virtual_padding:
        decision["refusal"] = "source stride residency needs a proved virtual-pad flat control"
        return control, decision
    s = control.conv
    if s.stride != 2:
        decision["refusal"] = "existing unit-stride families retain their selection"
        return control, decision
    legal = []
    refusals = []
    for packed in (False, True) if row_residue else (False,):
        try:
            legal.append(source_stride_resource_layout(s, row_residue=packed))
        except ValueError as failure:
            refusals.append(dict(row_residue=packed, reason=str(failure)))
    if not legal:
        decision["refusal"] = refusals
        return control, decision
    candidate, resource_decision = min(legal, key=lambda item: len(item[0].row_tiles))
    resource_decision["layout_refusals"] = refusals
    from gemmini.lower.primitive.convolution.flat import command_counts as flat_counts

    old = flat_counts(s, wide_a=control.wide_a, band_rows=control.band_rows, virtual_padding=control.virtual_padding)
    nonzero_rows = sum(
        n
        for start in range(0, s.oh, control.band_rows)
        for _, _, y, x, count in spatial_runs(s, min(control.band_rows, s.oh - start))
        for kh in range(3)
        for kw in range(3)
        for _, n, zero in padding_segments(s, start + y, x, count, kh, kw)
        if not zero
    )
    channel_blocks = _ceil_div(_ceil_div(s.cout, F.DIM), s.bn)
    output_bytes = s.oh * s.ow * s.cout * (4 if s.output_dtype == "i32" else 1)
    old_bytes = nonzero_rows * s.cin * channel_blocks + old["weight_bytes"] + output_bytes
    computes = 9 * (s.cin // F.DIM) * _ceil_div(s.cout, F.DIM) * len(candidate.row_tiles)
    new_bytes = s.h * s.w * s.cin + 9 * s.cin * s.cout + output_bytes
    decision.update(
        control=dict(
            padded_issue=old["padded_array_issue_cycles"],
            requested_bytes=old_bytes,
            score=old["padded_array_issue_cycles"] + _ceil_div(old_bytes, 16),
        ),
        candidate=dict(
            padded_issue=computes * F.DIM, requested_bytes=new_bytes, score=computes * F.DIM + _ceil_div(new_bytes, 16)
        ),
        resources=resource_decision,
        compiler_options=dict(
            source_stride=True,
            rows_per_tile=candidate.rows_per_tile,
            weight_base=candidate.bbase,
            bn=candidate.conv.bn,
            row_residue=candidate.row_residue,
        ),
    )
    decision["applied"] = decision["candidate"]["score"] < decision["control"]["score"]
    decision["refusal"] = (
        None if decision["applied"] else "source stride residency does not lower issue/traffic estimate"
    )
    return (candidate if decision["applied"] else control), decision


def select_cached_reduction_weights(control):
    """Rank an explicit admitted complete-weight placement by issued B traffic.

    Existing flat spatial geometry, source K and all numeric facts are retained.
    Requested transfers establish this candidate's search rank, not measured
    profitability: bank service, code size and overlap remain separate gates.
    """
    decision = dict(
        applied=False,
        automatic_policy=False,
        performance="UNKNOWN",
        timing_claim=False,
        selection="explicit complete reduction weights; rank by B requests",
    )
    if not isinstance(control, GoldenFlatConv):
        decision["refusal"] = "requires the selected flat convolution family"
        return control, decision
    try:
        candidate = control.with_emission_options(cached_reduction_weights=True)
    except ValueError as error:
        decision["refusal"] = str(error)
        return control, decision
    from gemmini.lower.primitive.convolution.flat import command_counts

    def counts(cached):
        return command_counts(
            control.conv,
            wide_a=control.wide_a,
            band_rows=control.band_rows,
            virtual_padding=control.virtual_padding,
            cached_reduction_weights=cached,
        )

    old, new = counts(False), counts(True)
    decision.update(
        control=dict(mvin_b=old["mvin_b"], weight_bytes=old["weight_bytes"]),
        candidate=dict(mvin_b=new["mvin_b"], weight_bytes=new["weight_bytes"]),
        resources=dict(
            weight_interval=[candidate.weight_base, F.SPAD_ROWS],
            activation_interval=[0, candidate.shape.bm * (4 if candidate.wide_a else 1) * F.DIM],
        ),
        compute=old["compute"],
        padded_array_issue_cycles=old["padded_array_issue_cycles"],
    )
    decision["applied"] = (new["weight_bytes"], new["mvin_b"]) < (old["weight_bytes"], old["mvin_b"])
    decision["refusal"] = None if decision["applied"] else "complete weights do not lower requested B work"
    return (candidate if decision["applied"] else control), decision


def select_kernel(
    shape,
    *,
    flat_spatial=False,
    virtual_padding=False,
    resident_stripes=False,
    source_stride_resident=False,
    source_stride_row_residue=False,
    spatial_command_loops=False,
    cached_reduction_weights=False,
):
    if type(cached_reduction_weights) is not bool or (cached_reduction_weights and not flat_spatial):
        raise ValueError("cached convolution weights need boolean selection and flat scheduling")
    if cached_reduction_weights:
        control, kind = select_kernel(
            shape,
            flat_spatial=flat_spatial,
            virtual_padding=virtual_padding,
            resident_stripes=resident_stripes,
            source_stride_resident=source_stride_resident,
            source_stride_row_residue=source_stride_row_residue,
            spatial_command_loops=spatial_command_loops,
        )
        selected, decision = select_cached_reduction_weights(control)
        selected.cached_reduction_weight_decision = decision
        return selected, "spatial_flat_cached_reduction_weights" if decision["applied"] else kind
    if type(spatial_command_loops) is not bool or (spatial_command_loops and not flat_spatial):
        raise ValueError("spatial command loops require boolean selection and flat spatial scheduling")
    if type(resident_stripes) is not bool:
        raise ValueError("resident stripe policy selection must be boolean")
    if virtual_padding and (not flat_spatial or shape.explicit_halo):
        raise ValueError("virtual padding requires unpadded spatial schedule")
    if type(source_stride_resident) is not bool:
        raise ValueError("source stride residency selection must be boolean")
    if type(source_stride_row_residue) is not bool or (source_stride_row_residue and not source_stride_resident):
        raise ValueError("source stride row residue selection needs source stride residency")
    if source_stride_resident:
        if not flat_spatial or not virtual_padding:
            raise ValueError("source stride residency needs spatial scheduling and proved virtual padding")
        control, kind = select_kernel(
            shape,
            flat_spatial=flat_spatial,
            virtual_padding=virtual_padding,
            resident_stripes=resident_stripes,
            spatial_command_loops=spatial_command_loops,
        )
        selected, decision = choose_source_stride_resident(control, row_residue=source_stride_row_residue)
        selected.source_stride_decision = decision
        return selected, "resident_source_stride_planes" if decision["applied"] else kind
    if resident_stripes:
        if not flat_spatial or not virtual_padding:
            raise ValueError("resident stripe policy requires proved virtual padding and spatial scheduling")
        control, kind = select_kernel(
            shape,
            flat_spatial=flat_spatial,
            virtual_padding=virtual_padding,
            spatial_command_loops=spatial_command_loops,
        )
        selected, decision = _resident_stripe_choice(control)
        selected.resident_stripe_decision = decision
        return selected, "resident_full_k_stripes" if decision["applied"] else kind
    if flat_spatial and eligible(shape, virtual_padding=virtual_padding):
        # Keep at least the existing channel block. Prefer a multiple of four
        # tiles so all full B DMA commands transfer 64 adjacent channels.
        mt = _ceil_div(shape.oh * shape.ow, F.DIM)
        capacity = F.ACC_ROWS // (mt * F.DIM)
        nt = _ceil_div(shape.cout, F.DIM)
        bn = min(capacity, max(4, _ceil_div(nt, 4) * 4))
        if bn >= 4:
            bn = bn // 4 * 4
        shape = replace(shape, bn=bn, wide_b=True)
        return GoldenFlatConv(
            shape,
            wide_a=True,
            separate_b_bank=True,
            virtual_padding=virtual_padding,
            loop_spatial=spatial_command_loops,
        ), "spatial_flat_wide_a_separate_b"
    if flat_spatial and (shape.explicit_halo or virtual_padding):
        rows = choose_band_rows(shape, virtual_padding=virtual_padding)
        return GoldenFlatConv(
            shape,
            wide_a=True,
            separate_b_bank=True,
            band_rows=rows,
            virtual_padding=virtual_padding,
            loop_spatial=spatial_command_loops,
        ), "spatial_banded_wide_a_separate_b"
    return GoldenConv(shape), "output_row"
