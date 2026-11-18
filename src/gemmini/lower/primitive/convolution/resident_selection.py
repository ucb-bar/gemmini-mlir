"""Select explicit resident-convolution resource and command variants."""

from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from typing import ClassVar
from xdsl.dialects import llvm
from xdsl.dialects.builtin import IntegerAttr, StringAttr, i64
from gemmini.lower.primitive.abi.options import ResidentConvEmissionOptions
from gemmini.lower.primitive.dense.kernel import GoldenGemm, Shape, _ceil_div, _groups
from gemmini.lower.primitive import encoding as isa
from gemmini.lower.primitive import resources as F
from gemmini.lower.primitive.convolution.resident import GoldenResidentConv


@dataclass(frozen=True)
class ResidentConvOptions:
    rows_per_tile: int = 1
    loop_channels: bool = False
    prefetch_b: bool = False


def choose_compact_resident(conv, *, prefetch_b=False):
    """Derive an opt-in schedule from spatial span and declared resources.

    This is a target compiler policy, independent of source provenance or model
    identity. The largest legal adjacent-row group reduces mesh padding and
    ordinary channel loops bound code size. Resource refusal leaves selection
    of an alternative schedule to the caller; this is no universal speed claim.
    """
    conv.validate()
    if conv.w + 2 > F.DIM:
        raise ValueError("resident width plus halo exceeds DIM")
    rows = min(conv.h, 1 + (F.DIM - conv.w) // (conv.w + 2))
    if type(prefetch_b) is not bool:
        raise ValueError("resident weight prefetch selection must be boolean")
    options = ResidentConvOptions(rows_per_tile=rows, loop_channels=not prefetch_b, prefetch_b=prefetch_b)
    return GoldenResidentConv(conv, **asdict(options)), options


def retain_resident_commands(control, *, source_stride_only=False):
    """Apply one explicit command choice to an already admitted resident layout.

    Preserve all declared constructor facts and prior resource decisions.
    Profitability is deliberately absent: smaller bodies can lose from extra
    CPU issue work, and measured alternatives belong in shared plan selection.
    """
    if type(source_stride_only) is not bool:
        raise ValueError("source stride command family selection must be boolean")
    decision = {
        "applied": False,
        "selection": "explicit opt-in; profitability not inferred",
        "refusal": "selected family is not resident channel planes",
        "timing_claim": False,
    }
    if type(control) is not GoldenResidentConv:
        return control, decision
    if source_stride_only and not control.source_stride:
        return control, dict(
            decision,
            refusal="explicit source stride command policy excludes this resident layout",
        )
    selected = control.with_emission_options(compact_commands=True)
    for name in ("resident_stripe_decision", "source_stride_decision"):
        if hasattr(control, name):
            setattr(selected, name, getattr(control, name))
    decision.update(
        applied=True,
        refusal=None,
        rows_per_tile=selected.rows_per_tile,
        prefetch_b=selected.prefetch_b,
        input_plane_rows=selected.plane,
        weight_base=selected.bbase,
        source_stride=selected.source_stride,
        row_residue=selected.row_residue,
        source_reduction_order="increasing HWIO; exact original command/pointer sequence",
    )
    return selected, decision


def issue_resident_weight_packets(control, *, tiles=2, include_flat_planes=True):
    """Choose explicitly requested packet granularity on a proved resident layout."""
    if type(tiles) is not int or not 1 <= tiles <= 4:
        raise ValueError("weight issue tiles must be an integer in 1..4")
    if type(include_flat_planes) is not bool:
        raise ValueError("flat-plane packet admission must be boolean")
    decision = {
        "applied": False,
        "automatic_policy": False,
        "timing_claim": False,
        "performance": "UNKNOWN",
        "selection": "explicit weight packet lookahead",
    }
    if type(control) is not GoldenResidentConv:
        return control, dict(decision, refusal="Current family has no proved complete resident input")
    if control.flat_spatial_planes and not include_flat_planes:
        return control, dict(
            decision,
            refusal="Flat spatial planes excluded by explicit packet layout policy",
        )
    try:
        selected = control.with_emission_options(prefetch_b=True, compact_commands=True, weight_issue_tiles=tiles)
    except ValueError as failure:
        return control, dict(decision, refusal=str(failure))
    for name in ("resident_stripe_decision", "source_stride_decision"):
        if hasattr(control, name):
            setattr(selected, name, getattr(control, name))
    decision.update(
        applied=True,
        refusal=None,
        weight_issue_tiles=tiles,
        input_reserved_interval=[0, (control.conv.cin // F.DIM) * control.plane],
        weight_slots=[[base, base + min(tiles, control.conv.bn) * F.DIM] for base in selected.bases],
        accumulator_rows=len(control.row_tiles) * control.conv.bn * F.DIM,
        output_panel_tiles=control.conv.bn,
        source_reduction_order="Increasing HWIO K for every output; only N packet interleaving changes",
        lifetime="Immutable complete A; current and next B packets occupy disjoint banks; same private ACC destinations and stores",
        CPU_commands="Retained bounded ordinary K and spatial loops",
        whole_timing="UNKNOWN",
    )
    selected.weight_issue_decision = decision
    return selected, decision


def select_flat_resident_planes(control):
    """Explicitly replace a proved virtual-pad flat band with complete A.

    Horizontal-tap planes remove halo lanes from the mesh row sequence. The
    capacity proof covers all three immutable copies, live weight storage and
    the complete output accumulator panel. No timing estimate selects shapes.
    """
    from gemmini.lower.primitive.convolution.flat import GoldenFlatConv

    decision = {
        "applied": False,
        "automatic_policy": False,
        "performance": "UNKNOWN",
        "timing_claim": False,
        "selection": "explicit flat kw-plane residency",
    }
    if type(control) is not GoldenFlatConv or not control.virtual_padding:
        return control, dict(decision, refusal="Requires proved virtual-pad flat convolution")
    try:
        selected = GoldenResidentConv(
            control.conv,
            flat_spatial_planes=True,
            compact_commands=True,
            store_plan=control.store_plan,
        )
    except ValueError as failure:
        return control, dict(decision, refusal=str(failure))
    decision.update(
        applied=True,
        refusal=None,
        input_reserved_interval=[0, control.conv.cin // F.DIM * selected.plane],
        kw_plane_rows=(control.conv.h + 2) * control.conv.w,
        channel_plane_rows=selected.plane,
        weight_reserved_interval=[
            selected.bbase,
            selected.bbase + control.conv.bn * F.DIM,
        ],
        accumulator_rows=len(selected.row_tiles) * control.conv.bn * F.DIM,
        flat_output_tiles=len(selected.row_tiles),
        source_reduction_order="Original increasing HWIO K for every output",
        lifetime="Disjoint partitioned immutable A planes remain live through all N panels; B is reloaded per increasing K; completed ACC is stored before reuse",
        layout="source cell(ki,kw,padded_y,x)=NHWC(padded_y-1,x+kw-1,ki*DIM+lane) or static zero",
        requested_DMA="Payload only; physical DRAM and overlap UNKNOWN",
    )
    selected.flat_resident_decision = decision
    return selected, decision


def place_resident_spatial_tail(control):
    """Move a short independent tile within an admitted stationary-B group.

    This explicit modifier retains every source/resource/numeric choice. It
    leaves unsupported layouts unchanged and does not infer profitability.
    """
    decision = {
        "applied": False,
        "automatic_policy": False,
        "performance": "UNKNOWN",
        "timing_claim": False,
        "selection": "explicit stationary-B spatial tail placement",
    }
    if type(control) is not GoldenResidentConv:
        return control, dict(decision, refusal="Requires an admitted resident layout")
    if control.tail_before_last_full:
        return control, dict(decision, refusal="Short tile placement already selected")
    try:
        selected = control.with_emission_options(tail_before_last_full=True)
    except ValueError as failure:
        return control, dict(decision, refusal=str(failure))
    for name in (
        "resident_stripe_decision",
        "source_stride_decision",
        "flat_resident_decision",
        "weight_issue_decision",
    ):
        if hasattr(control, name):
            setattr(selected, name, getattr(control, name))
    tiles = len(control.row_tiles)
    decision.update(
        applied=True,
        refusal=None,
        original_spatial_order=list(range(tiles)),
        selected_spatial_order=[0, tiles - 1, *range(1, tiles - 1)],
        source_reduction_order="Increasing HWIO K for every output; no reassociation",
        lifetime="Same complete immutable A, stationary B and private ACC cells; both stores before reuse and completion fence unchanged",
        primitive_work="Same complete command multiset and ordered DMA/config/fence/store subsequence",
        execute_geometry="Short compute followed by garbage preload; actual issue/dispatch/overlap remains unknown",
    )
    selected.resident_spatial_tail_decision = decision
    return selected, decision


def command_counts(s, *, rows_per_tile=1):
    """Exact primitive counts and transferred activation bytes for this schedule."""
    g = GoldenResidentConv(s, rows_per_tile=rows_per_tile)
    kt, nt = _ceil_div(s.cin, F.DIM), _ceil_div(s.cout, F.DIM)
    bloads = sum(_ceil_div(min(s.bn, nt - d), 4) for d in range(0, nt, s.bn))
    compute = 9 * kt * nt * len(g.row_tiles)
    return {
        "mvin_a": (2 * _ceil_div(s.w + 2, F.DIM) + s.h * (2 + _ceil_div(s.w, F.DIM))) * _ceil_div(s.cin, 4 * F.DIM),
        "mvin_b": 9 * kt * bloads,
        "compute": compute,
        "preload": compute,
        "mvout": s.oh * (nt if s.output_dtype == "i32" else bloads),
        "padded_array_issue_cycles": compute * F.DIM,
        "activation_dram_bytes": s.h * s.w * s.cin,
        "resident_input_rows": kt * g.plane,
        "input_plane_stride": g.plane,
        "accumulator_rows": len(g.row_tiles) * s.bn * F.DIM,
        "weight_base_row": g.bbase,
        "host_im2col_bytes": 0,
    }
