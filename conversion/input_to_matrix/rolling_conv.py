"""Lower checked rolling row lifetimes to Gemmini loads and strided mesh reads."""

from dataclasses import asdict
from math import ceil, gcd, prod

from conversion.input_to_matrix import direct_conv
from merlin.compiler.target.common.pipeline.program_limits import AddressWindow
from merlin.compiler.target.systolic.spatial.rolling_window import (
    emit_grouped_rolling_window,
    emit_rolling_window,
    materialize_grouped_rolling_window,
    materialize_rolling_window,
    propose_rolling_window,
    rolling_window_text,
)


class RollingUnavailable(ValueError):
    """The current window or target cannot use the optional row ring."""


def _maximum(design, command, form, name, register_name, offset):
    fields = [
        field for instruction in design.isa["instructions"] if instruction["id"] == command
        for payload in instruction["payloads"] if payload["name"] == form
        for register in payload["registers"] if register["register"] == register_name
        for field in register["fields"] if field["name"] == name
    ]
    if len(fields) != 1 or fields[0]["offset"] != offset:
        raise RollingUnavailable(f"rolling convolution requires encoded field {command}.{form}.{register_name}.{name}")
    field = fields[0]
    return field.get("maximum", (1 << field["width"]) - 1)


def _row_bounds(design, dim, fused):
    operand = [
        ("MVIN", "move_in", "destination", "rs2"),
        ("MVIN2", "move_in", "destination", "rs2"),
        ("COMPUTE_PRELOADED", "compute", "a", "rs1"),
        ("PRELOAD", "preload", "preload", "rs1"),
    ]
    result = [("PRELOAD", "preload", "destination", "rs2"), ("MVOUT", "mvout", "source", "rs2")]
    if fused:
        result.append(("MVIN3", "move_in", "destination", "rs2"))
    for command, form, prefix, register in (*operand, *result):
        if (_maximum(design, command, form, f"{prefix}_rows", register, 48) < dim
                or _maximum(design, command, form, f"{prefix}_columns", register, 32) < dim):
            raise RollingUnavailable(f"rolling convolution tile exceeds {command} extent fields")

    def addressable(fields):
        return 1 + min(_maximum(design, command, form, f"{prefix}_row", register, 0)
                       for command, form, prefix, register in fields)

    return addressable(operand), addressable(result)

class _C:
    """Emit the counted unsigned comparisons and Euclidean row slots as C."""

    def __init__(self):
        self.lines = []
        self.depth = 2
        self.counter = 0

    def line(self, text):
        self.lines.append("    " * self.depth + text)

    def op(self, kind, lhs, rhs):
        operator = {"add": "+", "sub": "-", "mul": "*", "urem": "%"}[kind]
        return f"({lhs} {operator} {rhs})"

    def cmp(self, kind, lhs, rhs):
        if kind != "ult":
            raise ValueError(f"unknown unsigned comparison {kind}")
        return f"((uint64_t)({lhs}) < (uint64_t)({rhs}))"

    def loop(self, lower, upper, step, body):
        index = f"index{self.counter}"
        self.counter += 1
        self.line(f"for (int64_t {index} = {lower}; {index} < {upper}; {index} += {step}) {{")
        self.depth += 1
        body(index)
        self.depth -= 1
        self.line("}")


def emit(conv, design, mapping, symbol, source_identity, *, fused=False, group_rows=False):
    """Reuse complete padded source rows until their checked final consumer."""
    dim, scratch, accumulator = direct_conv.validate(conv, design, mapping, fused=fused)
    window = conv.window
    batch, _, _, channels = window.input_shape
    kh, kw = window.kernel
    oh, ow = window.output_spatial
    sh, sw = window.stride
    dh, dw = window.dilation
    _, left, _, _ = window.padding
    filters = conv.filters
    span = (kh - 1) * dh + 1
    if oh <= dh // gcd(sh, dh) or sh // gcd(sh, dh) >= kh:
        raise RollingUnavailable("rolling convolution requires vertically reused source taps")
    if sw > _maximum(design, "CONFIG", "execute", "a_stride", "rs1", 16):
        raise RollingUnavailable("horizontal stride exceeds the Gemmini execute stride field")

    # One DIM-wide channel plane per input-channel tile. Each valid source
    # pixel and padding pixel owns one row in each plane. The power-of-two
    # pitch makes the verified byte-to-local-row conversion exact.
    tile_count = (channels + dim - 1) // dim
    pixels = (ow - 1) * sw + (kw - 1) * dw + 1
    pitch_bytes = 1 << (pixels * tile_count * dim - 1).bit_length()
    local_addressable, result_addressable = _row_bounds(design, dim, fused)
    scratch_rows = min(scratch["rows"], local_addressable)
    result_rows = min(accumulator["rows"], result_addressable)
    bank_rows = min(scratch["rows"] // scratch["banks"], scratch_rows)
    pitch = pitch_bytes // dim
    if scratch["row_bytes"] != dim or pitch * span > bank_rows:
        raise RollingUnavailable("rolling convolution padded row ring does not fit one scratchpad bank")
    weight_rows = prod(window.kernel) * tile_count * dim
    panel = min((scratch_rows - pitch * span) // weight_rows, result_rows // dim,
                (filters + dim - 1) // dim)
    if panel < 1:
        raise RollingUnavailable("rolling convolution has no disjoint storage for a full weight panel")

    output_rows = 1
    if group_rows:
        programming = design.software["programming"]
        if (programming["ingress"], programming["retirement"], programming["completion"]["engine"]["load"]) != (
            "rocc_ready_valid", "reservation_tag_completion", "local rows written",
        ):
            raise RollingUnavailable("grouped rolling requires backpressure and independent load retirement")
        available = min(bank_rows, scratch_rows - panel * weight_rows)
        output_rows = min(16, oh, 1 + (available // pitch - span) // sh)
        if output_rows < 2:
            raise RollingUnavailable("grouped rolling requires two or more output rows without shrinking the weight panel")
    ring = propose_rolling_window(
        window, AddressWindow("scratchpad", 0, bank_rows * dim),
        source_identity=source_identity, alignment=pitch_bytes, slots=span + (output_rows - 1) * sh,
    )
    if ring.row_stride_bytes != pitch_bytes or ring.cache.start != 0:
        raise ValueError("rolling logical rows cannot be bound to the selected local row pitch")
    weight_base = ring.required_bytes // dim
    try:
        module = (materialize_grouped_rolling_window(ring, output_rows=output_rows)
                  if group_rows else materialize_rolling_window(ring))
    except ModuleNotFoundError as error:
        if error.name != "z3":
            raise
        raise RollingUnavailable("rolling convolution requires the Merlin z3-solver verification dependency") from error
    builder = _C()

    def lower(kind, fields):
        if kind == "stage_row":
            builder.line(
                f"{symbol}_stage(image, {fields['source_byte']}, {fields['valid']}, "
                f"{fields['cache_byte']} / DIM);"
            )
        elif kind in ("consume", "consume_group"):
            bias = "bias, " if fused else ""

            def consume(y):
                builder.line(f"{symbol}_row(weights, {bias}output, f, tiles, {fields['image']}, {y});")

            rows = fields.get("output_rows", 1)
            if rows == 1:
                consume(fields["output_y"])
            else:
                def consume_member(member):
                    consume(builder.op("add", fields["output_y"], member))
                    builder.line(f"if ({member} + 1 < {rows}) gemmini_fence();")

                builder.loop(0, rows, 1, consume_member)
        elif kind in ("await_transport", "complete"):
            builder.line("gemmini_fence();")
        return True  # The C statement order carries the verified linear effect tokens.

    proof = (emit_grouped_rolling_window(module, ring, builder, lower, output_rows=output_rows)
             if group_rows else emit_rolling_window(module, ring, builder, lower))
    first, last = ring.source_columns
    first, last = first + left, last + left
    last_pixel = (ow - 1) * sw + (kw - 1) * dw
    if not 0 <= first < last <= pixels == last_pixel + 1:
        raise ValueError("rolling physical pixel plane does not cover original read addresses")
    source = SOURCE.format(
        symbol=symbol, dim=dim, channels=channels, filters=filters, oh=oh, ow=ow,
        kh=kh, kw=kw, sh=sh, sw=sw, dh=dh, dw=dw, pixels=pixels, slots=ring.image_slots,
        pitch=pitch, first=first, last=last,
        weight_base=weight_base, panel=panel, loops="\n".join(builder.lines),
        result_type="elem_t" if fused else "acc_t",
        bias_argument="const acc_t *bias, " if fused else "",
        bias_setup="gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);" if fused else "",
        bias_seed=direct_conv.BIAS_SEED if fused else "",
        accumulate="1" if fused else "(tap || ch)", full_read=int(not fused),
    )
    schedule = rolling_window_text(module)
    panel_count = ceil(filters / (panel * dim))
    return source, schedule, {
        "plan": asdict(ring), "proof": proof, "panel_tiles": panel,
        "physical": {
            "padded_pixels": pixels, "channel_planes": tile_count, "input_row_stride": sw,
            "ring_scratchpad_rows": [0, weight_base], "scratchpad_bank_rows": bank_rows,
            "weight_scratchpad_rows": [weight_base, weight_base + panel * weight_rows],
            "accumulator_rows": [0, panel * dim],
            "padding": "zero move-in to every out-of-bounds physical pixel row",
            "completion": "full fence after staging each row group and before every reuse of accumulator or ring rows",
            "fences": {
                "transport": panel_count * batch * ceil(oh / output_rows),
                "consumer": panel_count * batch * oh * ceil(ow / dim),
            },
            **({"grouped_progress": ["rocc_ready_valid", "reservation_tag_completion", "local rows written"]}
               if group_rows else {}),
            "binding": {
                "transfer": "MVIN writes consecutive local rows and advances host by CONFIG.load.host_stride_bytes",
                "consume": "COMPUTE_PRELOADED reads A local rows separated by CONFIG.execute.a_stride",
                "addresses": "stage uses the verified byte slot divided by DIM; each padded x and channel tile maps to one local row",
            },
        },
    }


SOURCE = """
#include "include/gemmini.h"
_Static_assert(DIM == {dim} && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");

static inline void {symbol}_stage(const elem_t *image, int64_t source, bool valid, uint32_t slot) {{
    enum {{ C = {channels}, PIXELS = {pixels}, FIRST = {first}, LAST = {last} }};
    for (int ch = 0; ch < C; ch += DIM) {{
        int depth = C - ch < DIM ? C - ch : DIM;
        for (int x = 0; x < PIXELS;) {{
            bool load = valid && x >= FIRST && x < LAST;
            int end = !valid || x >= LAST ? PIXELS : (x < FIRST ? FIRST : LAST);
            int count = end - x < DIM ? end - x : DIM;
            const elem_t *host = load ? image + source + (x - FIRST) * C + ch : 0;
            gemmini_extended_mvin(host, slot + ch / DIM * PIXELS + x, depth, count);
            x += count;
        }}
    }}
}}

static inline void {symbol}_row(const elem_t *weights, {bias_argument}{result_type} *output,
                                int f, int tiles, int64_t batch, int64_t y) {{
    enum {{ C = {channels}, F = {filters}, OH = {oh}, OW = {ow}, KH = {kh}, KW = {kw},
            PIXELS = {pixels}, KT = (C + DIM - 1) / DIM, PANEL = {panel} }};
    for (int x = 0; x < OW; x += DIM) {{
        int rows = OW - x < DIM ? OW - x : DIM;
        {bias_seed}
        for (int tap = 0; tap < KH * KW; ++tap) {{
            uint32_t slot = ((y * {sh} + tap / KW * {dh}) % {slots}) * {pitch};
            int ix = x * {sw} + tap % KW * {dw};
            for (int ch = 0; ch < C; ch += DIM) {{
                int depth = C - ch < DIM ? C - ch : DIM;
                uint32_t a = slot + ch / DIM * PIXELS + ix;
                for (int j = 0; j < tiles; ++j) {{
                    int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                    uint32_t b = {weight_base} + ((tap * KT + ch / DIM) * PANEL + j) * DIM;
                    unsigned acc = (1u << 31) | ((unsigned){accumulate} << 30) | j * DIM;
                    gemmini_extended_preload(b, acc, cols, depth, cols, rows);
                    gemmini_extended_compute_preloaded(a, GARBAGE_ADDR, depth, rows, DIM, DIM);
                }}
            }}
        }}
        for (int j = 0; j < tiles; ++j) {{
            int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
            unsigned acc = (1u << 31) | ({full_read}u << 29) | j * DIM;
            gemmini_extended_mvout(output + ((batch * OH + y) * OW + x) * F + f + j * DIM, acc, cols, rows);
        }}
        if (x + DIM < OW) gemmini_fence();
    }}
}}

void {symbol}(const elem_t *image, const elem_t *weights, {bias_argument}{result_type} *output) {{
    enum {{ C = {channels}, F = {filters}, KH = {kh}, KW = {kw},
            KT = (C + DIM - 1) / DIM, PANEL = {panel} }};
    gemmini_flush(0);
    gemmini_extended_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0, {sw}, 0, 0);
    gemmini_config_ld(C);
    gemmini_extended3_config_ld(F, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_config_st(F * sizeof({result_type}));
    {bias_setup}
    for (int f = 0; f < F; f += PANEL * DIM) {{
        int tiles = F - f < PANEL * DIM ? (F - f + DIM - 1) / DIM : PANEL;
        for (int tap = 0; tap < KH * KW; ++tap)
            for (int ch = 0; ch < C; ch += DIM)
                for (int j = 0; j < tiles; ++j) {{
                    int cols = F - f - j * DIM < DIM ? F - f - j * DIM : DIM;
                    int depth = C - ch < DIM ? C - ch : DIM;
                    uint32_t slot = {weight_base} + ((tap * KT + ch / DIM) * PANEL + j) * DIM;
                    gemmini_extended_mvin2(weights + (tap * C + ch) * F + f + j * DIM, slot, cols, depth);
                }}
{loops}
    }}
}}
"""
