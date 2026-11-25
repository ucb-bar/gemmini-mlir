"""Batched, K-packed vertical boundary columns of horizontal convolution.

The horizontal-convolution route (``conv_flattened_rows``) leaves the output
columns whose horizontal window crosses the left/right zero padding to a
per-tap boundary path: one input band transfer, one full drain, one K=CI
product and one more full drain per kernel tap. This module is the opt-in
alternative selected by ``HORIZONTAL_BOUNDARY_BATCH=on``.

Rule. For a fixed boundary output column ``ox`` (a static integer: there are at
most ceil(pad/stride) such columns on each side) the taps whose input column
``ix = ox*SW - PL + kx`` lies inside the image form one contiguous interval
``[kx0, kx1)`` (unit horizontal dilation is an admission premise). For every
kernel row ``ky`` the original NHWC bytes of that interval are one contiguous
run ``(kx1-kx0)*CI`` long, and the original weight rows
``(ky*KW+kx)*CI+c`` for the same interval are one contiguous run of the same
length in the same order. The interval is therefore packed into the reduction
lanes exactly like the interior horizontal span, clipped to the valid taps:
lane ``q`` of chunk ``j`` is input ``(ix0 + (j*DIM+q)//CI, (j*DIM+q)%CI)`` and
weight row ``(ky*KW+kx0)*CI + j*DIM + q``. Omitted taps read only horizontal
zero padding, so every omitted product is exactly zero; the retained products
are the original products, accumulated in i32 (order-independent).

Vertical padding stays a device zero source: every row band of a tile is
partitioned into prefix-zero / in-bounds / suffix-zero rows by the same
helper (``vertical_bands``) for emission and for the host verification.

Ordering. Per output-row group (a capacity/epoch-bounded set of output-Y
tiles of one column) every input band and bias initialization is issued into
pairwise-disjoint private rows, followed by one real full completion; then
all products and stores; then one real last-use completion, exactly the
interior horizontal group protocol. The packed weights of a column panel are
loaded once after the previous group's last-use completion and remain
immutable until the column panel's last group completes.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from . import isa


_SCHEMA = 'backend.horizontal_boundary_columns.v1'


@dataclass(frozen=True)
class BoundaryColumn:
    output_x: int
    kernel_x: tuple[int, int]
    input_x: int
    lanes: int
    chunks: int
    column_panels: tuple[tuple[tuple[int, int], ...], ...]
    row_tiles: int


@dataclass(frozen=True)
class BoundaryPlan:
    window: object  # original Window2D
    output_channels: int
    bias: bool
    max_compute_pairs: int
    columns: tuple[BoundaryColumn, ...]

    # --- static geometry ---------------------------------------------------
    def slots(self, column):
        return self.window.kernel[0] * column.chunks

    def depth(self, column, chunk):
        return min(isa.DIM, column.lanes - chunk * isa.DIM)

    def lhs_row(self, column, tile, ky, chunk):
        return (tile * self.slots(column) + ky * column.chunks + chunk) * isa.DIM

    def lhs_rows(self, column):
        return column.row_tiles * self.slots(column) * isa.DIM

    def rhs_row(self, column, interval, ky, chunk):
        return self.lhs_rows(column) + (interval * self.slots(column) + ky * column.chunks + chunk) * isa.DIM

    def rhs_rows(self, column, panel):
        return len(panel) * self.slots(column) * isa.DIM

    def accumulator_row(self, column, interval, tile):
        return (interval * column.row_tiles + tile) * isa.DIM

    def group_pairs(self, column, panel, tiles):
        return self.slots(column) * len(panel) * tiles

    # --- verification ------------------------------------------------------
    def verify(self):
        """Exact source projection, storage disjointness and epoch budgets."""
        w = self.window
        batch, height, width, ci = w.input_shape
        kh, kw = w.kernel
        sh, sw = w.stride
        dh, dw = w.dilation
        pt, pl, pb, pr = w.padding
        oh, ow = w.output_spatial
        d = isa.DIM
        if dw != 1:
            raise ValueError('packed boundary columns require unit horizontal dilation')
        intervals = None
        seen = set()
        for column in self.columns:
            ox = column.output_x
            if type(ox) is not int or not 0 <= ox < ow or ox in seen:
                raise ValueError('boundary columns must be distinct original output columns')
            seen.add(ox)
            valid = [kx for kx in range(kw) if 0 <= ox * sw - pl + kx < width]
            kx0, kx1 = column.kernel_x
            if not valid or (kx0, kx1) != (valid[0], valid[-1] + 1) or len(valid) != kx1 - kx0:
                raise ValueError('boundary tap interval is not the exact contiguous valid window')
            if column.input_x != ox * sw - pl + kx0 or column.lanes != (kx1 - kx0) * ci:
                raise ValueError('boundary input embedding changed')
            if column.chunks != (column.lanes + d - 1) // d:
                raise ValueError('boundary lane chunks changed')
            # Exact source projection of every packed lane, and complete
            # coverage of the original (ky, kx, c) taps with in-bounds input.
            for ky in range(kh):
                covered = set()
                for chunk in range(column.chunks):
                    for lane in range(self.depth(column, chunk)):
                        q = chunk * d + lane
                        kx, c = kx0 + q // ci, q % ci
                        weight_row = (ky * kw + kx0) * ci + q
                        if weight_row != (ky * kw + kx) * ci + c:
                            raise ValueError('packed weight row is not the original tap row')
                        if column.input_x * ci + q != (ox * sw - pl + kx) * ci + c:
                            raise ValueError('packed input lane is not the original tap input')
                        covered.add((kx, c))
                omitted = {(kx, c) for kx in range(kw) for c in range(ci)} - covered
                if covered != {(kx, c) for kx in valid for c in range(ci)} or any(
                        0 <= ox * sw - pl + kx < width for kx, _ in omitted):
                    raise ValueError('packed taps do not cover exactly the in-bounds original taps')
            flat = tuple(item for panel in column.column_panels for item in panel)
            if intervals is None:
                intervals = flat
            end = 0
            for start, size in flat:
                if start != end or not 0 < size <= d:
                    raise ValueError('boundary column panels must partition the output channels')
                end += size
            if end != self.output_channels or flat != intervals:
                raise ValueError('boundary column panels do not cover the original output channels')
            if not 1 <= column.row_tiles <= (oh + d - 1) // d:
                raise ValueError('boundary row tiles out of range')
            for panel in column.column_panels:
                # Private storage: LHS slots, RHS slots and ACC tiles disjoint.
                lhs = [(self.lhs_row(column, t, ky, j), self.lhs_row(column, t, ky, j) + d)
                       for t in range(column.row_tiles) for ky in range(kh) for j in range(column.chunks)]
                rhs = [(self.rhs_row(column, i, ky, j), self.rhs_row(column, i, ky, j) + d)
                       for i in range(len(panel)) for ky in range(kh) for j in range(column.chunks)]
                spans = sorted(lhs + rhs)
                if any(a[1] > b[0] for a, b in zip(spans, spans[1:])) or spans[0][0] < 0 \
                        or spans[-1][1] > isa.SPAD_ROWS:
                    raise ValueError('boundary scratchpad rows overlap or exceed capacity')
                acc = sorted((self.accumulator_row(column, i, t), self.accumulator_row(column, i, t) + d)
                             for i in range(len(panel)) for t in range(column.row_tiles))
                if any(a[1] > b[0] for a, b in zip(acc, acc[1:])) or acc[-1][1] > isa.ACC_ROWS:
                    raise ValueError('boundary accumulator rows overlap or exceed capacity')
                if max(2, self.group_pairs(column, panel, column.row_tiles)) > self.max_compute_pairs:
                    raise ValueError('boundary group exceeds the admitted compute epoch')
            # Vertical bands partition every tile exactly, evaluated with the
            # same helper that emits them.
            for y0 in range(0, oh, d):
                rows = min(d, oh - y0)
                for ky in range(kh):
                    vy, prefix, end = vertical_bands(_Integers(), w, y0, rows, ky)
                    if not 0 <= prefix <= end <= rows:
                        raise ValueError('boundary vertical bands are not ordered')
                    for m in range(rows):
                        iy = (y0 + m) * sh + ky * dh - pt
                        inside = 0 <= iy < height
                        if inside != (prefix <= m < end):
                            raise ValueError('boundary vertical band disagrees with the original padding')
                        if inside and vy + prefix * sh - pt + (m - prefix) * sh != iy:
                            raise ValueError('boundary band source row is not the original input row')
        if not self.columns:
            raise ValueError('no boundary columns')
        return True

    def summary(self):
        self.verify()
        return dict(schema=_SCHEMA, mechanism='batched_packed_boundary_columns',
            columns=[dict(output_x=c.output_x, kernel_x=list(c.kernel_x), input_x=c.input_x,
                          lanes=c.lanes, chunks=c.chunks, reduction_tiles=self.slots(c),
                          row_tiles=c.row_tiles, column_panels=len(c.column_panels),
                          max_group_compute_pairs=max(self.group_pairs(c, p, c.row_tiles)
                                                      for p in c.column_panels))
                     for c in self.columns],
            original_tap_tiles=self.window.kernel[0] * self.window.kernel[1]
                * ((self.window.input_shape[-1] + isa.DIM - 1) // isa.DIM),
            max_compute_pairs=self.max_compute_pairs,
            lane_projection='lane q of chunk j: input (ix0+(j*DIM+q)//CI, (j*DIM+q)%CI); weight row (ky*KW+kx0)*CI+j*DIM+q',
            omitted_products='taps whose input column is horizontal padding (exact zeros)',
            completion='weights after previous last-use drain; group inputs+bias; full drain; products+stores; full drain',
            verified=['exact lane projection', 'valid-tap coverage', 'vertical band partition',
                      'disjoint private SPAD/ACC rows', 'compute epoch budget'])


class _Integers:
    """Host integers standing in for the control builder (verification only)."""

    def op(self, name, a, b, dtype='i64'):
        return dict(add=a + b, sub=a - b, mul=a * b,
                    udiv=a // b if b else 0, urem=a % b if b else 0)[name]

    def cmp(self, name, a, b):
        return dict(ult=a < b, ule=a <= b, eq=a == b, slt=a < b)[name]

    def select(self, predicate, yes, no):
        return yes if predicate else no


def vertical_bands(ops, window, first_y, rows, ky):
    """Return (virtual_row, prefix, end) for M rows first_y..first_y+rows-1.

    Rows [0, prefix) and [end, rows) read vertical zero padding; rows
    [prefix, end) read original input rows virtual_row + m*SH - PT.
    """
    sh = window.stride[0]
    pt = window.padding[0]
    height = window.input_shape[1]
    vy = ops.op('add', ops.op('mul', first_y, sh), ky * window.dilation[0])

    def clipped_before(limit):
        distance = ops.select(ops.cmp('ult', vy, limit), ops.op('sub', limit, vy), 0)
        before = ops.op('udiv', ops.op('add', distance, sh - 1), sh)
        return ops.select(ops.cmp('ult', before, rows), before, rows)
    return vy, clipped_before(pt), clipped_before(pt + height)


class _Folding:
    """Fold static integer control arithmetic before reaching the builder."""

    def __init__(self, builder):
        self.builder = builder

    def op(self, name, a, b, dtype='i64'):
        if type(a) is int and type(b) is int and dtype == 'i64':
            return _Integers().op(name, a, b)
        return self.builder.op(name, a, b)

    def cmp(self, name, a, b):
        return self.builder.cmp(name, a, b)

    def select(self, predicate, yes, no):
        if type(predicate) is bool:
            return yes if predicate else no
        return self.builder.select(predicate, yes, no)

    def branch(self, predicate, yes, no):
        return self.builder.branch(predicate, yes, no)

    def loop(self, start, stop, step, body):
        return self.builder.loop(start, stop, step, body)


def plan_boundary_columns(window, output_channels, column_intervals, boundary_x, *, bias,
                          max_compute_pairs):
    """Capacity/epoch-bounded packed plan, or None to keep the incumbent."""
    batch, height, width, ci = window.input_shape
    kh, kw = window.kernel
    sw = window.stride[1]
    pl = window.padding[1]
    oh, _ = window.output_spatial
    d = isa.DIM
    if window.dilation[1] != 1 or not boundary_x:
        return None
    intervals = tuple(column_intervals)
    columns = []
    for ox in boundary_x:
        valid = [kx for kx in range(kw) if 0 <= ox * sw - pl + kx < width]
        if not valid:
            # A column with no in-bounds tap has no product; keep the incumbent.
            return None
        kx0, kx1 = valid[0], valid[-1] + 1
        lanes = (kx1 - kx0) * ci
        chunks = (lanes + d - 1) // d
        slots = kh * chunks
        tiles = (oh + d - 1) // d
        best = None
        for width_blocks in range(len(intervals), 0, -1):
            rhs = width_blocks * slots * d
            limit = min(tiles, isa.ACC_ROWS // (width_blocks * d),
                        (isa.SPAD_ROWS - rhs) // (slots * d) if rhs < isa.SPAD_ROWS else 0,
                        max_compute_pairs // (slots * width_blocks))
            if limit >= 1:
                best = (width_blocks, limit)
                break
        if best is None:
            return None
        width_blocks, row_tiles = best
        panels = tuple(intervals[i:i + width_blocks] for i in range(0, len(intervals), width_blocks))
        columns.append(BoundaryColumn(ox, (kx0, kx1), ox * sw - pl + kx0, lanes, chunks, panels, row_tiles))
    plan = BoundaryPlan(window, output_channels, bool(bias), max_compute_pairs, tuple(columns))
    try:
        plan.verify()
    except ValueError:
        return None
    return plan


def emit_boundary_columns(plan, builder, lower, complete, *, epoch=None):
    """Emit the verified plan through the horizontal route's effect encoder."""
    if type(plan) is not BoundaryPlan:
        raise ValueError('a verified boundary plan is required')
    plan.verify()
    ops = _Folding(builder)
    w = plan.window
    batch, height, width, ci = w.input_shape
    kh, kw = w.kernel
    sh = w.stride[0]
    pt = w.padding[0]
    oh, ow = w.output_spatial
    d = isa.DIM
    stride_elements = sh * width * ci
    pairs = 0
    # The preceding interior groups completed; keep the incumbent boundary
    # entry drain so the first weight rewrite has an explicit completion.
    complete('before_vertical_boundary', {})
    for column in plan.columns:
        ox = column.output_x
        for panel in column.column_panels:
            for ni, (start, size) in enumerate(panel):
                for ky in range(kh):
                    for j in range(column.chunks):
                        lower('load_weight', dict(reduction_row=(ky * kw + column.kernel_x[0]) * ci + j * d,
                            output_column=start, local_row=plan.rhs_row(column, ni, ky, j),
                            rows=plan.depth(column, j), columns=size))

            def group(image_index, first_y, row_counts, column=column, panel=panel, ox=ox):
                plan_pairs = plan.group_pairs(column, panel, len(row_counts))
                if epoch is not None:
                    epoch.require(max(2, plan_pairs))
                for t, rows in enumerate(row_counts):
                    y = ops.op('add', first_y, t * d)
                    for ky in range(kh):
                        vy, prefix, end = vertical_bands(ops, w, y, rows, ky)
                        for j in range(column.chunks):
                            local = plan.lhs_row(column, t, ky, j)
                            depth = plan.depth(column, j)

                            def issue(zero, begin, length, local=local, depth=depth, j=j, vy=vy):
                                def nonempty():
                                    if zero:
                                        offset = 0
                                    else:
                                        source_y = ops.op('sub', ops.op('add', vy, ops.op('mul', begin, sh)), pt)
                                        offset = ops.op('add', ops.op('mul', ops.op('add',
                                            ops.op('mul', image_index, height), source_y), width * ci),
                                            column.input_x * ci + j * d)
                                    lower('load_input', dict(zero=zero, first_element=offset,
                                        local_row=ops.op('add', local, begin), rows=length,
                                        columns=depth, row_stride_elements=stride_elements))
                                ops.branch(ops.cmp('ult', 0, length), nonempty, lambda: None)
                            issue(True, 0, prefix)
                            issue(False, prefix, ops.op('sub', end, prefix))
                            issue(True, end, ops.op('sub', rows, end))
                commons = {}
                for ni, (start, size) in enumerate(panel):
                    for t, rows in enumerate(row_counts):
                        output = ops.op('add', ops.op('mul', ops.op('add', ops.op('mul', image_index, oh),
                            ops.op('add', first_y, t * d)), ow), ox)
                        commons[ni, t] = dict(output_row=output, output_column=start, rows=rows,
                            columns=size, accumulator_row=plan.accumulator_row(column, ni, t),
                            output_row_stride=ow)
                        if plan.bias:
                            lower('initialize_bias', commons[ni, t])
                complete('vertical_boundary_group_ready', {})
                for ky in range(kh):
                    for j in range(column.chunks):
                        for ni in range(len(panel)):
                            for t in range(len(row_counts)):
                                lower('compute', dict(commons[ni, t], lhs_row=plan.lhs_row(column, t, ky, j),
                                    rhs_row=plan.rhs_row(column, ni, ky, j), depth=plan.depth(column, j),
                                    bias=plan.bias, first_reduction=(ky == 0 and j == 0),
                                    fresh_weights=True))
                for ni in range(len(panel)):
                    for t in range(len(row_counts)):
                        lower('store', commons[ni, t])
                complete('vertical_boundary_group_last_use', {})
                return plan_pairs

            def image(index, column=column, group=group):
                full, tail = divmod(oh, d)
                whole, rest = divmod(full, column.row_tiles)
                if whole:
                    builder.loop(0, whole, 1, lambda g: group(index,
                        ops.op('mul', g, column.row_tiles * d), (d,) * column.row_tiles))
                rows = (d,) * rest + ((tail,) if tail else ())
                if rows:
                    group(index, whole * column.row_tiles * d, rows)
            builder.loop(0, batch, 1, image)
            pairs = max(pairs, plan.group_pairs(column, panel, column.row_tiles))
    return dict(plan.summary(), max_issued_group_pairs=pairs)
