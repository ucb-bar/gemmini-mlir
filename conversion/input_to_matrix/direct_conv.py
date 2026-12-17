"""Emit counted 2-D convolution loops over the declared signed tile mapping."""

from math import prod

from merlin.compiler.target.systolic.convolution.dense_views import pointwise_dense_view
from merlin.contracts.isa.policy import forbidden, refuse
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


COMMANDS = ("FLUSH", "CONFIG", "MVIN", "MVIN2", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT")


def validate(conv, design, mapping, *, fused=False):
    """Validate the mapping, arithmetic, storage and commands shared by window paths."""
    window = conv.window
    channels = window.input_shape[-1]
    kh, kw = window.kernel
    if not conv.fits_index_width(32):
        raise ValueError("direct convolution geometry exceeds the native loop index range")
    if not bounded_signed_dot(design, mapping, channels * kh * kw):
        raise ValueError("the convolution reduction exceeds the signed accumulator contract")
    row = design.software["mappings"][mapping]
    dim = row["tile"][0]
    if row["tile"] != [dim] * 3 or row["transpose_weights"]:
        raise ValueError("window lowering requires a square untransposed tile mapping")
    scratch = design.memory(row["operand_storage"])
    accumulator = design.memory(row["result_storage"])
    if scratch["rows"] < 2 * dim or accumulator["rows"] < dim:
        raise ValueError("window lowering requires two operand tiles and one accumulator tile")
    modes = {item["id"] for item in design.isa["instructions"]}
    commands = (*COMMANDS, "MVIN3") if fused else COMMANDS
    if not set(commands) <= modes:
        raise ValueError("the design is missing a direct window command")
    refuse(forbidden(design), commands, "direct convolution")
    bindings = design.software["readout_bindings"][mapping]
    if fused and ("scaled" not in bindings or not any("bias_preload" in binding for binding in bindings.values())):
        raise ValueError("direct convolution needs a declared scaled readout and bias preload")
    return dim, scratch, accumulator


def emit(conv, design, mapping, symbol, *, drain=True, fused=False):
    """Return the direct routine and its optional no-copy pointwise view."""
    dim, scratch, accumulator = validate(conv, design, mapping, fused=fused)
    window = conv.window
    batch, height, width, channels = window.input_shape
    kh, kw = window.kernel
    oh, ow = window.output_spatial
    sh, sw = window.stride
    dh, dw = window.dilation
    top, left, _, _ = window.padding
    filters = conv.filters
    positions = batch * prod(window.output_spatial)
    view = pointwise_dense_view(window, filters, output_shape=(positions, filters)) if drain else None
    # The counted sender increments its signed index by a whole tile at the tail.
    last_increment = (positions + dim - 1) // dim * dim
    if view is not None and last_increment < 1 << 31:
        # The underlying ABI already passes contiguous NHWC, HWIO and positions-by-filters.
        # Sweep the same physical buffers as one row so a tile can cross image-row boundaries.
        batch, height, width = 1, 1, positions
        oh, ow = height, width
        dh, dw = (1, 1)
        receipt = view.record()
    else:
        receipt = None
    taps = kh * kw * ((channels + dim - 1) // dim)
    panel = min((scratch["rows"] - dim) // (taps * dim), accumulator["rows"] // dim,
                (filters + dim - 1) // dim)
    programming = design.software["programming"]
    if not drain and (programming["hazard_policy"] != "hardware_reservation_station"
                      or programming["issue_order"] != "dependency_ready_per_queue"):
        raise ValueError("overlapping window tiles requires ordered Gemmini reservation-station hazards")
    source = SOURCE.format(symbol=symbol, dim=dim, panel=max(1, panel), resident=int(panel > 0), drain=int(drain),
                           result_type="elem_t" if fused else "acc_t",
                           bias_argument="const acc_t *bias, " if fused else "",
                           bias_setup="gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);" if fused else "",
                           bias_seed=BIAS_SEED if fused else "", accumulate="1" if fused else "(tap || ch)",
                           full_read=int(not fused),
                           batch=batch, height=height, width=width, ci=channels, co=filters,
                           kh=kh, kw=kw, oh=oh, ow=ow, sh=sh, sw=sw, dh=dh, dw=dw, top=top, left=left)
    return source, receipt


BIAS_SEED = """
                    for (int j = 0; j < tiles; ++j) {
                        int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                        gemmini_extended_mvin3(bias + f + j * DIM, (1u << 31) | j * DIM, cols, rows);
                    }"""


SOURCE = """
#include "include/gemmini.h"
_Static_assert(DIM == {dim} && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");
void {symbol}(const elem_t *image, const elem_t *weights, {bias_argument}{result_type} *output) {{
    enum {{ B = {batch}, H = {height}, W = {width}, C = {ci}, F = {co},
            KH = {kh}, KW = {kw}, OH = {oh}, OW = {ow}, PANEL = {panel},
            KT = (C + DIM - 1) / DIM }};
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_config_ld({sw} * C);
    gemmini_extended3_config_ld(F, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_config_st(F * sizeof({result_type}));
    {bias_setup}
    for (int f = 0; f < F; f += PANEL * DIM) {{
        int tiles = F - f < PANEL * DIM ? (F - f + DIM - 1) / DIM : PANEL;
        if ({resident}) {{
            for (int tap = 0; tap < KH * KW; ++tap)
                for (int ch = 0; ch < C; ch += DIM)
                    for (int j = 0; j < tiles; ++j) {{
                        int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                        int depth = C - ch < DIM ? C - ch : DIM;
                        int slot = (1 + (tap * KT + ch / DIM) * PANEL + j) * DIM;
                        gemmini_extended_mvin2(weights + (tap * C + ch) * F + f + j * DIM, slot, cols, depth);
                    }}
        }}
        for (int b = 0; b < B; ++b)
            for (int y = 0; y < OH; ++y)
                for (int x = 0; x < OW; x += DIM) {{
                    int rows = OW - x < DIM ? OW - x : DIM;
                    {bias_seed}
                    for (int tap = 0; tap < KH * KW; ++tap) {{
                        int iy = y * {sh} + tap / KW * {dh} - {top};
                        int ix = x * {sw} + tap % KW * {dw} - {left};
                        for (int ch = 0; ch < C; ch += DIM) {{
                            int depth = C - ch < DIM ? C - ch : DIM;
                            if ((unsigned)iy >= H) {{
                                gemmini_extended_mvin(0, 0, depth, rows);
                            }} else if (ix >= 0 && ix + (rows - 1) * {sw} < W) {{
                                gemmini_extended_mvin(image + ((b * H + iy) * W + ix) * C + ch, 0, depth, rows);
                            }} else {{
                                // Valid coordinates form one contiguous run in tile row order.
                                int first = ix < 0 ? (-ix + {sw} - 1) / {sw} : 0;
                                if (first > rows) first = rows;
                                int end = ix < W ? (W - 1 - ix) / {sw} + 1 : 0;
                                if (end > rows) end = rows;
                                if (end < first) end = first;
                                if (first)
                                    gemmini_extended_mvin(0, 0, depth, first);
                                if (first < end)
                                    gemmini_extended_mvin(image + ((b * H + iy) * W + ix + first * {sw}) * C + ch,
                                                         first, depth, end - first);
                                if (end < rows)
                                    gemmini_extended_mvin(0, end, depth, rows - end);
                            }}
                            for (int j = 0; j < tiles; ++j) {{
                                int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                                int slot = {resident} ? (1 + (tap * KT + ch / DIM) * PANEL + j) * DIM : DIM;
                                if (!{resident})
                                    gemmini_extended_mvin2(weights + (tap * C + ch) * F + f + j * DIM, slot, cols, depth);
                                unsigned acc = (1u << 31) | ((unsigned){accumulate} << 30) | j * DIM;
                                gemmini_extended_preload(slot, acc, cols, depth, cols, rows);
                                gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, depth, rows, DIM, DIM);
                            }}
                        }}
                    }}
                    for (int j = 0; j < tiles; ++j) {{
                        int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                        unsigned acc = (1u << 31) | ({full_read}u << 29) | j * DIM;
                        gemmini_extended_mvout(output + ((b * OH + y) * OW + x) * F + f + j * DIM, acc, cols, rows);
                    }}
                    if ({drain}) gemmini_fence();
                }}
        gemmini_fence();
    }}
}}
"""
