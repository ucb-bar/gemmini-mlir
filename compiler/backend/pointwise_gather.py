"""Unpadded strided 1x1 convolution as a dense GEMM over gathered input pixels.

A stride-(sh,sw) 1x1 convolution without padding is the product of the
(batch*OH*OW, CI) matrix of sampled input pixels with the (CI, CO) weights.
Unlike the unit-stride view, sampled pixels are not one contiguous matrix, so
only the LHS addressing changes: logical LHS row ``r`` is input pixel
``(b, y*sh, x*sw)`` of ``r = (b*OH + y)*OW + x`` and its columns are that
pixel's contiguous NHWC channels. Every dense family (retained, segmented,
streaming, traffic-selected, batched initializers) keeps its own checked
logical schedule; each logical LHS tile load is realised as one strided-row
move-in per maximal affine run of its rows (rows of one output scanline are
``sw*CI`` elements apart, the configured LHS load pitch). A 16-row tile may
therefore span several output rows with full PE-row occupancy.

The same emitter code runs over Python integers to verify, before any command
is issued, that every LHS load instance of the selected final schedule maps
every element to its exact source coordinate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod

from . import isa


@dataclass(frozen=True)
class StridedRowGather:
    """Exact logical-row -> NHWC element map of a sampled unpadded window."""
    input_shape: tuple[int, int, int, int]
    stride: tuple[int, int]

    def __post_init__(self):
        if (type(self.input_shape) is not tuple or len(self.input_shape) != 4
                or type(self.stride) is not tuple or len(self.stride) != 2
                or any(type(v) is not int or v <= 0 for v in (*self.input_shape, *self.stride))):
            raise ValueError('strided gather requires positive integer NHWC shape and stride')
        if prod(self.input_shape) >= 1 << 62:
            raise ValueError('strided gather exceeds signed 64-bit address arithmetic')

    @property
    def output_spatial(self):
        _, height, width, _ = self.input_shape
        return (height - 1) // self.stride[0] + 1, (width - 1) // self.stride[1] + 1

    @property
    def rows(self):
        oh, ow = self.output_spatial
        return self.input_shape[0] * oh * ow

    @property
    def channels(self):
        return self.input_shape[3]

    @property
    def row_stride_elements(self):
        """Element distance of consecutive samples on one output scanline."""
        return self.stride[1] * self.channels

    def source_element(self, row, column=0):
        """Independent reference projection of logical LHS element (row, column)."""
        batch, height, width, channels = self.input_shape
        oh, ow = self.output_spatial
        if not (0 <= row < self.rows and 0 <= column < channels):
            raise ValueError('logical LHS element outside the sampled source')
        image, spatial = divmod(row, oh * ow)
        y, x = divmod(spatial, ow)
        return ((image * height + y * self.stride[0]) * width + x * self.stride[1]) * channels + column

    @property
    def period(self):
        """Rows per maximal affine run family: OW, widened only where exact.

        Consecutive scanlines (and images) continue one arithmetic progression
        only when the projected step across their boundary equals the in-row
        pitch; checked on the reference projection, never assumed.
        """
        oh, ow = self.output_spatial
        step = self.row_stride_elements
        period = ow
        if oh > 1 and self.source_element(ow) - self.source_element(ow - 1) == step:
            period = oh * ow
            if self.input_shape[0] > 1 and self.source_element(oh * ow) - self.source_element(oh * ow - 1) == step:
                period = self.rows
        return period

    def max_runs(self, rows=isa.DIM):
        period = self.period
        if period >= self.rows:
            return 1
        return 1 + -(-(rows - 1) // period)

    def record(self):
        oh, ow = self.output_spatial
        return dict(schema='merlin.pointwise_strided_gather.view.v1', input_shape=list(self.input_shape),
                    stride=list(self.stride), output_spatial=[oh, ow], rows=self.rows,
                    channels=self.channels, row_stride_elements=self.row_stride_elements,
                    period_rows=self.period, max_runs_per_tile=self.max_runs(),
                    mapping='row r=(b*OH+y)*OW+x -> ((b*H+y*sh)*W+x*sw)*CI + column')

    # One emitter for both LLVM and the concrete verification replay.
    def emit_row_element(self, ix, row):
        batch, height, width, channels = self.input_shape
        oh, ow = self.output_spatial
        image = ix.udiv(row, oh * ow)
        y = ix.urem(ix.udiv(row, ow), oh)
        x = ix.urem(row, ow)
        element = ix.add(ix.mul(image, height), ix.mul(y, self.stride[0]))
        element = ix.add(ix.mul(element, width), ix.mul(x, self.stride[1]))
        return ix.mul(element, channels)

    def emit_load(self, ix, row, rows, column, local, issue):
        """Issue ``issue(first_element, local_row, count)`` per affine run.

        ``row``/``rows`` are the logical tile's first row and extent (at most
        DIM), ``column`` its first channel and ``local`` its first private row.
        Runs are maximal within one period; each is one strided-row move-in.
        """
        period = self.period
        if period >= self.rows:
            issue(ix.add(self.emit_row_element(ix, row), column), local, rows)
            return
        first = ix.min(rows, ix.sub(period, ix.urem(row, period)))
        issue(ix.add(self.emit_row_element(ix, row), column), local, first)
        for index in range(1, self.max_runs()):
            start = ix.add(first, (index - 1) * period)
            def run(start=start):
                count = ix.min(period, ix.sub(rows, start))
                source = ix.add(self.emit_row_element(ix, ix.add(row, start)), column)
                issue(source, ix.add(local, start), count)
            ix.when(ix.lt(start, rows), run)


class IntIndex:
    """Concrete unsigned 64-bit index semantics used by the verification replay."""
    MASK = (1 << 64) - 1

    def add(self, a, b): return (a + b) & self.MASK
    def sub(self, a, b): return (a - b) & self.MASK
    def mul(self, a, b): return (a * b) & self.MASK
    def udiv(self, a, b): return a // b
    def urem(self, a, b): return a % b
    def min(self, a, b):
        # Signed minimum, as the LLVM emission's smin.
        sa = a - (1 << 64) if a >> 63 else a
        sb = b - (1 << 64) if b >> 63 else b
        return (sa if sa <= sb else sb) & self.MASK
    def lt(self, a, b): return a < b
    def when(self, predicate, body):
        if predicate:
            body()


class LLVMIndex:
    """The same index operations as i64 LLVM values; constants fold."""

    def __init__(self, fb):
        from merlin.compile.scheduling.llvm_program import FnBuilderControlAdapter
        self.fb = fb
        self.control = FnBuilderControlAdapter(fb)
        self.ints = IntIndex()

    def _v(self, value):
        return self.fb.const(value) if type(value) is int else value

    def _binary(self, name, a, b):
        if type(a) is int and type(b) is int:
            return getattr(self.ints, name)(a, b)
        method = dict(add='add_i', sub='sub_i', mul='mul_i', udiv='udiv_i', urem='urem_i', min='smin')[name]
        return getattr(self.fb, method)(self._v(a), self._v(b))

    def add(self, a, b): return self._binary('add', a, b)
    def sub(self, a, b): return self._binary('sub', a, b)
    def mul(self, a, b): return self._binary('mul', a, b)
    def udiv(self, a, b): return self._binary('udiv', a, b)
    def urem(self, a, b): return self._binary('urem', a, b)
    def min(self, a, b): return self._binary('min', a, b)
    def lt(self, a, b):
        if type(a) is int and type(b) is int:
            return a < b
        return self.control.cmp('ult', self._v(a), self._v(b))
    def when(self, predicate, body):
        self.control.branch(predicate, body, lambda: None)


class _ConcreteIndexBuilder:
    """FnBuilder index surface over Python integers: replays counted emission."""

    def const(self, value, ty=None):
        return int(value)

    def add(self, op):
        raise ValueError('concrete schedule replay met a non-constant index operation')

    def add_i(self, a, b):
        return a + b

    def mul_i(self, a, b):
        return a * b

    def for_loop(self, start, stop, step, body, *, retain_loop=False):
        for index in range(start, stop, step):
            body(index)


def lhs_load_instances(schedule):
    """Every LHS move-in of the final schedule, replayed through its own emitter."""
    loads = []
    def collect(instruction, arguments, metadata=None):
        if instruction == 'gemmini_mvin_lhs':
            loads.append(tuple(int(arguments[k]) for k in ('dram_row', 'dram_col', 'rows', 'cols', 'addr')))
    schedule.emit_llvm(_ConcreteIndexBuilder(), collect)
    return loads


def verify_loads(view, loads, k):
    """Check each load's runs against the reference projection, element-exactly.

    For every load instance: the runs partition its rows in order, each run
    is 1..DIM rows at local row ``addr+start``, and every element (i, j)
    issued as ``first + (i-start)*pitch + j`` equals
    ``source_element(row+i, column+j)``. NHWC channels are contiguous, so for
    fixed i both sides are affine in j with unit slope; equality at j=0 and at
    j=cols-1 (checked) gives every element. All accesses stay in bounds.
    """
    if not loads:
        raise ValueError('strided gather schedule has no LHS loads to verify')
    ints, pitch = IntIndex(), view.row_stride_elements
    total = prod(view.input_shape)
    runs_seen, checked = {}, set()
    for row, column, rows, cols, addr in loads:
        key = (row, column, rows, cols)
        if key in checked:
            continue
        checked.add(key)
        if not (1 <= rows <= isa.DIM and 1 <= cols and 0 <= column and column + cols <= k
                and 0 <= row and row + rows <= view.rows):
            raise ValueError('LHS load lies outside the sampled logical matrix: ' + repr(key))
        runs = []
        view.emit_load(ints, row, rows, column, 0, lambda first, local, count: runs.append((first, local, count)))
        expected_local = 0
        for first, local, count in runs:
            if local != expected_local or not 1 <= count <= isa.DIM:
                raise ValueError('gather runs do not partition the LHS tile rows: ' + repr((key, runs)))
            for i in range(count):
                for j in (0, cols - 1):
                    issued = first + i * pitch + j
                    if issued != view.source_element(row + local + i, column + j) or not 0 <= issued < total:
                        raise ValueError('gathered LHS element differs from its source coordinate: '
                                         + repr((key, local + i, j)))
            expected_local += count
        if expected_local != rows:
            raise ValueError('gather runs do not cover the LHS tile rows: ' + repr((key, runs)))
        runs_seen[len(runs)] = runs_seen.get(len(runs), 0) + 1
    return dict(load_instances=len(loads), distinct_loads=len(checked),
                runs_per_load_histogram={str(n): c for n, c in sorted(runs_seen.items())},
                check='exact per-element source projection of every LHS load instance of the final schedule')


class LhsGather:
    """Binding used by ``lower_dense``: LHS pitch, terminal move-ins, verification."""

    def __init__(self, view, source):
        self.view = view
        self.source = source
        self.verification = None

    @property
    def load_stride_bytes(self):
        return self.view.row_stride_elements  # i8 elements

    def verify(self, schedule, *, m, k):
        if m != self.view.rows or k != self.view.channels:
            raise ValueError('dense dimensions differ from the sampled source view')
        self.verification = verify_loads(self.view, lhs_load_instances(schedule), k)
        return self.verification

    def emit(self, ctx, arguments):
        from .dense_readout import _pack
        if self.verification is None:
            raise ValueError('strided gather emission requires its verified schedule')
        fb = ctx.fb
        ix = LLVMIndex(fb)
        cols = arguments['cols']
        def issue(first, local, count):
            ctx.emit(isa.FUNCT['mvin'], ctx.ptr(self.source, first), _pack(fb, local, count, cols))
        self.view.emit_load(ix, arguments['dram_row'], arguments['rows'], arguments['dram_col'],
                            arguments['addr'], issue)


def _geometry(ctx, ifm, rhs, dst, attributes):
    """Admit an unpadded non-unit-stride 1x1 NHWC convolution; reuse dense checks."""
    from .pointwise import _qualify
    attrs = dict(attributes or {})
    shape = tuple(ctx.spec(ifm)['shape'])
    kernel = tuple(attrs.get('kernel', ()))
    stride = tuple(attrs.get('stride', (1, 1)))
    padding = tuple(attrs.get('padding', (0, 0, 0, 0)))
    if len(padding) == 2:
        padding = (*padding, *padding)
    if (len(shape) != 4 or len(kernel) != 4 or kernel[:2] != (1, 1) or len(stride) != 2
            or stride == (1, 1) or tuple(attrs.get('dilation', (1, 1))) != (1, 1) or any(padding)):
        raise ValueError('strided gather requires an unpadded unit-dilation non-unit-stride 1x1 source')
    view = StridedRowGather(tuple(int(v) for v in shape), tuple(int(v) for v in stride))
    oh, ow = view.output_spatial

    class SampledRows:
        def spec(self, name):
            spec = ctx.spec(name)
            return {**spec, 'shape': [shape[0], oh, ow, shape[-1]]} if name == ifm else spec
    # The established dense-view admission checks dtypes, kernel extent,
    # output/seed shapes and epilogues against the sampled row domain.
    _, zero_seed = _qualify(SampledRows(), ifm, rhs, dst, {**attrs, 'stride': (1, 1)})
    scales = attrs.get('acc_scale_by_column')
    if scales is not None and len(set(map(float, scales))) > 1:
        raise ValueError('strided gather keeps mixed per-column readout on the incumbent route')
    return view, zero_seed


def can_lower_strided_gather(ctx, ifm, rhs, dst, attributes=None):
    try:
        _geometry(ctx, ifm, rhs, dst, attributes)
        return True
    except (KeyError, TypeError, ValueError):
        return False


def prefers_strided_gather(ctx, ifm, rhs, dst, attributes=None):
    """F4b row-pass rule: dense M passes strictly fewer than convolution passes."""
    from .pointwise import pointwise_row_occupancy
    if not can_lower_strided_gather(ctx, ifm, rhs, dst, attributes):
        return False
    try:
        convolution, dense = pointwise_row_occupancy(ctx, ifm, attributes)
    except (KeyError, TypeError, ValueError):
        return False
    return dense < convolution


def lower_strided_gather(ctx, ifm, rhs, dst, attributes=None):
    """Lower through ``lower_dense`` with exact gathered LHS move-ins.

    Raises ``ValueError`` before issuing any command when the selected final
    schedule fails the per-element gather verification.
    """
    from .dense import lower_dense
    attrs = dict(attributes or {})
    view, zero_seed = _geometry(ctx, ifm, rhs, dst, attrs)
    m, k, n = view.rows, view.channels, int(attrs['kernel'][3])
    index = getattr(ctx, '_strided_gather_count', 0)
    ctx._strided_gather_count = index + 1
    prefix = '_strided_gather_' + str(index) + '_'
    aliases = {}
    for role, name, shape in (('rhs', rhs, (k, n)), ('output', dst, (m, n))):
        alias = prefix + role
        ctx.register(alias, ctx.buffer(name), shape, ctx.spec(name)['dtype'])
        aliases[role] = alias
    init = attrs.get('accumulator_init')
    if init:
        alias = prefix + 'initializer'
        ctx.register(alias, ctx.buffer(init), (m, n), 'i32')
        attrs['accumulator_init'] = alias
    if zero_seed:
        name = prefix + 'source_zero'
        ctx.constant(name, (n,), 'i32', (0,) * n)
        attrs['bias'] = name
    gather = LhsGather(view, ifm)
    dense = lower_dense(ctx, ifm, aliases['rhs'], aliases['output'], m=m, k=k, n=n,
                        attributes=attrs, lhs_gather=gather)
    receipt = dict(schema='merlin.pointwise_strided_gather.v1', source_view=view.record(),
                   dimensions=[m, k, n], source_buffers=dict(input=ifm, weights=rhs, output=dst),
                   matrix_aliases=aliases, lhs_load_pitch_bytes=gather.load_stride_bytes,
                   verification=gather.verification, dense_schedule=dense,
                   initializer='source_zero' if zero_seed else ('matrix' if init else (
                       'bias' if attrs.get('bias') else 'first_product_overwrite')),
                   payload_copies=0)
    ctx.metadata.setdefault('pointwise_strided_gather', []).append(receipt)
    return receipt
