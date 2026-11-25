"""K-segmented resident spatial convolution panels: layout, selection and exact effects."""

from dataclasses import replace
import operator

import numpy as np
import pytest

from backend import isa
from backend.context import EmissionContext
from backend.conv_input_transfers import plan_spatial_input_transfers
from backend.conv_spatial_panels import _prepare
from backend.conv_spatial_segments import (
    emit_k_segments, plan_segment_rhs_transfers, plan_spatial_k_segments, requested_traffic,
)
from backend.conv_spatial_epochs import plan_spatial_compute_group
from merlin.compile.scheduling.affine_gather_runs import (
    ConvolutionSegmentedPanel, plan_convolution_segmented_panel,
)
from merlin.compile.scheduling.block_schedule import Geometry
from merlin.compile.scheduling.convolution_output_groups import (
    ConvolutionSegmentedOutputGroup, plan_convolution_segmented_output_group,
)

GEOMETRY = Geometry(16, 16384, None, 1024, True)


class Integers:
    """Host integer stand-in for the LLVM control builder."""

    def op(self, name, a, b, dtype='i64'):
        return {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul,
                'udiv': operator.floordiv, 'urem': operator.mod, 'and': operator.and_}[name](a, b)

    def cmp(self, name, a, b):
        a %= 1 << 64
        b %= 1 << 64
        return {'ult': operator.lt, 'ule': operator.le, 'eq': operator.eq, 'slt': operator.lt}[name](a, b)

    def select(self, predicate, yes, no):
        return yes if predicate else no

    def loop(self, start, stop, step, body):
        for index in range(start, stop, step):
            body(index)

    def branch(self, predicate, yes, no):
        (yes if predicate else no)()


def context(shape, kernel, co, *, stride=(1, 1), padding=(1, 1, 1, 1), bias=True):
    kh, kw, ci = kernel
    window_h = (shape[1] + padding[0] + padding[2] - kh) // stride[0] + 1
    window_w = (shape[2] + padding[1] + padding[3] - kw) // stride[1] + 1
    tensors = dict(
        X=dict(shape=list(shape), dtype='i8', role='input'),
        W=dict(shape=[kh * kw * ci, co], dtype='i8', role='weight'),
        Y=dict(shape=[shape[0] * window_h * window_w, co], dtype='i32', role='output'))
    attrs = dict(kernel=[kh, kw, ci, co], stride=list(stride), padding=list(padding),
                 output_dtype='i32', epilogue=['bias_add'] if bias else [])
    if bias:
        attrs['bias'] = 'B'
        tensors['B'] = dict(shape=[co], dtype='i32', role='bias')
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  *[dict(tensor=n, access='read') for n in ('X', 'W', *(['B'] if bias else []))],
                  dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb), attrs


def prepared_for(shape, kernel, co, **kwargs):
    ctx, attrs = context(shape, kernel, co, **kwargs)
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs, allow_wide=True)
    assert prepared is not None
    return prepared


# ---------------------------------------------------------------------------------------------
# Shared planner
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('rows,unit,buffers', [(1, 1, 1), (2, 4, 2), (4, 4, 2), (4, 1, 1)])
def test_segment_buffers_are_injective_disjoint_and_bounded(rows, unit, buffers):
    panel = plan_convolution_segmented_panel((3, 3, 512, 512), GEOMETRY, private_rows_owned=True,
        row_blocks=rows, lhs_rows=max(rows, unit) * 16, segment_unit=unit, buffers=buffers,
        max_column_blocks=32)
    assert panel.column_blocks == min(32, 1024 // (16 * rows))
    assert panel.reduction_tiles % panel.segment_tiles == 0 and panel.segment_tiles % unit == 0
    assert panel.buffers == buffers
    for active in (1, panel.column_blocks):
        rows_used = set()
        for segment in range(min(panel.segments, 2)):
            starts = [panel.rhs_row(segment, slot, n, active_column_blocks=active)
                      for slot in range(panel.segment_tiles) for n in range(active)]
            assert len(set(starts)) == len(starts)
            assert min(starts) >= panel.lhs_rows
            assert max(starts) + 16 <= GEOMETRY.operand_rows
            rows_used.add(tuple(starts))
        # Consecutive segments alternate buffers when double-buffered.
        assert len(rows_used) == min(buffers, panel.segments)
    # A larger segment would not fit (largest admissible divisor is chosen).
    bigger = [s for s in range(panel.segment_tiles + unit, panel.reduction_tiles + 1, unit)
              if panel.reduction_tiles % s == 0]
    for s in bigger:
        copies = min(buffers, panel.reduction_tiles // s)
        assert copies * s * panel.column_blocks * 16 > GEOMETRY.operand_rows - panel.lhs_rows
    group = plan_convolution_segmented_output_group(panel, 49, row_blocks=rows)
    spans = sorted((group.accumulator_row(r, n), group.accumulator_row(r, n) + 16)
                   for r in range(group.row_blocks) for n in range(panel.column_blocks))
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[-1][1] <= GEOMETRY.accumulator_rows


def test_segment_admission_refuses_partial_tiles_units_and_forged_layouts():
    kwargs = dict(private_rows_owned=True, row_blocks=1, lhs_rows=16)
    assert plan_convolution_segmented_panel((3, 3, 17, 32), GEOMETRY, **kwargs) is None
    assert plan_convolution_segmented_panel((3, 3, 48, 32), GEOMETRY, segment_unit=4,
                                            **dict(kwargs, lhs_rows=64)) is None
    assert plan_convolution_segmented_panel((3, 3, 64, 32), GEOMETRY, **dict(kwargs, lhs_rows=8)) is None
    with pytest.raises(ValueError, match='private resource epoch'):
        plan_convolution_segmented_panel((3, 3, 64, 32), GEOMETRY, row_blocks=1, lhs_rows=16)
    with pytest.raises(ValueError, match='buffer'):
        plan_convolution_segmented_panel((3, 3, 64, 32), GEOMETRY, buffers=3, **kwargs)
    # Not even one unit of RHS fits above the LHS rows.
    assert plan_convolution_segmented_panel((3, 3, 64, 32), replace(GEOMETRY, operand_rows=32),
                                            **kwargs) is None
    panel = plan_convolution_segmented_panel((3, 3, 64, 64), GEOMETRY, buffers=2, **kwargs)
    for change in ({'rhs_base': 8}, {'lhs_rows': panel.rhs_base + 16}, {'segment_tiles': 5},
                   {'rhs_rows': panel.rhs_rows - 16}, {'buffers': 3},
                   {'accumulator_capacity_rows': panel.accumulator_rows - 16},
                   {'rhs_base': GEOMETRY.operand_rows - 16}):
        with pytest.raises(ValueError, match='bounded tile windows'):
            replace(panel, **change)
    with pytest.raises(ValueError, match='leaves'):
        panel.rhs_row(panel.segments, 0, 0)
    with pytest.raises(ValueError, match='leaves'):
        panel.rhs_row(0, panel.segment_tiles, 0)
    with pytest.raises(ValueError, match='output group exceeds'):
        ConvolutionSegmentedOutputGroup(panel, 2)
    assert type(panel) is ConvolutionSegmentedPanel


# ---------------------------------------------------------------------------------------------
# General traffic rule
# ---------------------------------------------------------------------------------------------

def incumbent(prepared, rows=4):
    group = plan_spatial_compute_group(prepared, max_row_blocks=rows)
    return prepared if group is None else replace(prepared, group=group.group, epoch=group.epoch)


@pytest.mark.parametrize('mode', ['drain', 'overlap'])
def test_long_reduction_small_spatial_extent_selects_accumulator_resident_columns(mode):
    prepared = incumbent(prepared_for((1, 7, 7, 512), (3, 3, 512), 512))
    assert prepared.group.panel.column_blocks == 3
    chosen = plan_spatial_k_segments(prepared, mode=mode, max_row_blocks=4, input_blocks=True)
    assert chosen is not None
    panel = chosen.group.panel
    assert (chosen.group.row_blocks, panel.column_blocks) == (4, 16)
    assert chosen.selected['phases'] == 2 and chosen.incumbent['phases'] == 11
    assert chosen.selected['accumulator_rows_used'] == isa.ACC_ROWS
    assert chosen.selected['rhs_bytes'] == chosen.incumbent['rhs_bytes'] == 9 * 512 * 512
    assert chosen.selected['requested_bytes'] < chosen.incumbent['requested_bytes']
    assert panel.buffers == (2 if mode == 'overlap' else 1)
    assert panel.rhs_base + panel.rhs_rows <= isa.SPAD_ROWS and panel.lhs_rows >= 64
    pairs = (panel.reduction_tiles if mode == 'overlap' else panel.segment_tiles) * 16 * 4
    chosen.epoch.require(pairs)


@pytest.mark.parametrize('shape,kernel,co,rows', [
    ((1, 14, 14, 256), (3, 3, 256), 256, 4),   # several M groups: RHS reloads outweigh gathers
    ((1, 56, 56, 64), (3, 3, 64), 64, 4),      # complete-K panel already holds every column
    ((1, 7, 7, 512), (3, 3, 512), 512, 1),     # one live row: four RHS traversals
])
def test_rule_keeps_incumbent_when_requested_bytes_do_not_fall(shape, kernel, co, rows):
    prepared = prepared_for(shape, kernel, co)
    if rows > 1:
        prepared = incumbent(prepared, rows)
    assert plan_spatial_k_segments(prepared, mode='overlap', max_row_blocks=rows, input_blocks=True) is None


def test_traffic_model_counts_only_valid_gathered_bytes():
    prepared = prepared_for((1, 3, 3, 16), (3, 3, 16), 16)
    t = requested_traffic(prepared, column_blocks=1, row_blocks=1)
    # Each output reads (valid y taps) x (valid x taps) input pixels of 16 channels.
    assert t['input_bytes'] == (2 + 3 + 2) * (2 + 3 + 2) * 16
    assert t['rhs_bytes'] == 9 * 16 * 16


# ---------------------------------------------------------------------------------------------
# Exact effects on a functional model of the emitted commands
# ---------------------------------------------------------------------------------------------

def simulate(prepared, *, mode, rows, unit, operand_rows, max_columns, data_seed=7):
    p = prepared.source.plan
    w = p.window
    batch, h, width, ci = w.input_shape
    kh, kw = w.kernel
    co = p.output_channels
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    geometry = Geometry(16, operand_rows, None, 1024, True)
    panel = plan_convolution_segmented_panel((kh, kw, ci, co), geometry, private_rows_owned=True,
        row_blocks=rows, lhs_rows=max(rows, unit) * 16, segment_unit=unit,
        buffers=2 if mode == 'overlap' else 1, max_column_blocks=max_columns)
    group = plan_convolution_segmented_output_group(panel, pixels, row_blocks=rows)
    prepared = replace(prepared, group=group, epoch=replace(prepared.epoch, max_compute_pairs=1 << 20))
    inputs = plan_spatial_input_transfers(ci, w.stride[1], 0, panel.rhs_base) if unit == 4 else None
    full, last = divmod(co, 16)
    phases, tail = divmod(full, panel.column_blocks)
    signatures = ([(16,) * panel.column_blocks] if phases else []) + (
        [(16,) * tail + ((last,) if last else ())] if tail or last else [])
    rhs_plans = plan_segment_rhs_transfers(prepared, signatures) if unit == 4 else None

    rng = np.random.default_rng(data_seed)
    image = rng.integers(-128, 128, (batch, h, width, ci)).astype(np.int64)
    weights = rng.integers(-128, 128, (kh * kw * ci, co)).astype(np.int64)
    bias = rng.integers(-5000, 5000, co).astype(np.int64)
    sp = np.full((operand_rows, 16), 1 << 40, dtype=np.int64)
    acc = np.full((1024, 16), 1 << 40, dtype=np.int64)
    out = np.full((pixels, co), 1 << 40, dtype=np.int64)
    written = np.zeros((pixels, co), dtype=int)
    order = {}
    events = dict(load_input=0, load_weight=0, compute=0, store=0, initialize_bias=0, complete=0)

    def lower(kind, f):
        events[kind] += 1
        if kind == 'load_input':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    row = f['local_row'] + (c // 16) * 16 + r
                    assert 0 <= row < panel.lhs_rows
                    sp[row, c % 16] = 0 if f['zero'] else image.reshape(-1)[
                        f['first_element'] + r * f['row_stride_elements'] + c]
        elif kind == 'load_weight':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    row = f['local_row'] + (c // 16) * 16 + r
                    assert panel.rhs_base <= row < panel.rhs_base + panel.rhs_rows
                    sp[row, c % 16] = weights[f['reduction_row'] + r, f['output_column'] + c]
        elif kind == 'initialize_bias':
            acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']] = \
                bias[f['output_column']:f['output_column'] + f['columns']]
        elif kind == 'compute':
            a = sp[f['lhs_row']:f['lhs_row'] + f['rows'], :f['depth']]
            b = sp[f['rhs_row']:f['rhs_row'] + f['depth'], :f['columns']]
            assert (np.abs(a) < 256).all() and (np.abs(b) < 256).all(), 'read an unwritten operand row'
            value = a @ b
            target = acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']]
            if f['first_reduction'] and not f['bias']:
                target[...] = value
            else:
                assert (np.abs(target) < 1 << 40).all(), 'accumulated into an unseeded tile'
                target += value
            key = (f['output_row'], f['output_column'])
            order.setdefault(key, []).append(f['rhs_row'])
        elif kind == 'store':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    out[f['output_row'] + r, f['output_column'] + c] = acc[f['accumulator_row'] + r, c]
                    written[f['output_row'] + r, f['output_column'] + c] += 1
        else:
            raise AssertionError(kind)

    def complete(kind, fields):
        events['complete'] += 1

    receipt = emit_k_segments(prepared, Integers(), lower, complete, rhs_plans, inputs, None, None, mode=mode)
    pt, pl, pb, pr = w.padding
    padded = np.pad(image, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    sh, sw = w.stride
    expected = np.zeros((batch, oh, ow, co), dtype=np.int64) + (bias if p.bias and prepared.attributes.get('bias') else 0)
    kernel = weights.reshape(kh, kw, ci, co)
    for y in range(kh):
        for x in range(kw):
            expected += padded[:, y:y + oh * sh:sh, x:x + ow * sw:sw] @ kernel[y, x]
    assert (written == 1).all()
    assert np.array_equal(out, expected.reshape(pixels, co))
    # Every output tile consumed exactly the complete reduction once.
    assert all(len(v) == panel.reduction_tiles for v in order.values())
    return panel, group, receipt, events


@pytest.mark.parametrize('mode', ['drain', 'overlap'])
@pytest.mark.parametrize('shape,kernel,co,stride,padding,rows,unit,operand_rows,columns,bias', [
    ((1, 7, 6, 64), (3, 3, 64), 40, (1, 1), (1, 1, 1, 1), 2, 4, 64 + 2 * 12 * 2 * 16, 2, True),
    ((1, 7, 6, 64), (3, 3, 64), 40, (1, 1), (1, 1, 1, 1), 2, 4, 64 + 2 * 12 * 2 * 16, 2, False),
    ((2, 5, 5, 32), (3, 3, 32), 35, (2, 2), (1, 0, 1, 1), 3, 1, 48 + 2 * 6 * 3 * 16, 3, True),
    ((1, 9, 9, 128), (3, 3, 128), 48, (2, 2), (1, 1, 1, 1), 4, 4, 64 + 2 * 24 * 3 * 16, 3, False),
    ((1, 4, 4, 16), (2, 2, 16), 16, (1, 1), (0, 0, 0, 0), 1, 1, 16 + 2 * 1 * 1 * 16, 1, True),
])
def test_segmented_effects_reproduce_exact_integer_convolution(shape, kernel, co, stride, padding, rows,
                                                              unit, operand_rows, columns, bias, mode):
    prepared = prepared_for(shape, kernel, co, stride=stride, padding=padding, bias=bias)
    panel, group, receipt, events = simulate(prepared, mode=mode, rows=rows, unit=unit,
                                             operand_rows=operand_rows, max_columns=columns)
    assert panel.segments > 1 or panel.reduction_tiles == 4
    assert receipt['segments'] == panel.segments and receipt['k_segment_mode'] == mode
    tiles = (co + 15) // 16
    phases = (tiles + panel.column_blocks - 1) // panel.column_blocks
    pixels = shape[0] * prepared.source.plan.window.output_spatial[0] * prepared.source.plan.window.output_spatial[1]
    groups = (pixels + 16 * group.row_blocks - 1) // (16 * group.row_blocks)
    later = panel.segments - 1 if mode == 'drain' else 0
    assert events['complete'] == phases * groups * (3 + later)


def test_lowering_selects_segments_only_when_knob_enabled(monkeypatch):
    import backend.conv_spatial_panels as panels
    from merlin.compile import tuning_knobs

    def run(choice):
        def fake(name, *, default, values, root=None):
            table = dict(CONV_SPATIAL_K_SEGMENTS=choice, CONV_SPATIAL_EPOCHS='pair_m',
                         CONV_SPATIAL_GROUP_ROWS=4, CONV_INPUT_TRANSFERS='block64',
                         CONV_RHS_TRANSFERS='with_input_block64', CONV_UNIFORM_STORES='batched',
                         CONV_SOURCE_COORDINATES='primitive')
            return table.get(name, default)
        monkeypatch.setattr(tuning_knobs, 'knob', fake)
        import backend.conv_spatial_epochs as epochs
        monkeypatch.setattr(epochs, 'knob', fake)
        ctx, attrs = context((1, 7, 7, 512), (3, 3, 512), 512)
        receipt = panels.lower(ctx, 'X', 'W', 'Y', attrs, allow_wide=True)
        ctx.finish()
        return receipt

    off = run('off')
    assert off['mechanism'] == 'flattened_spatial_convolution_panels' and 'k_segments' not in off
    on = run('overlap')
    assert on['mechanism'] == 'k_segmented_spatial_convolution_panels'
    assert on['k_segments']['selected']['phases'] == 2 and on['n_phase_tiles'] == 16
    assert on['rhs_block_transfers'] and on['input_block_transfers'] is not None
