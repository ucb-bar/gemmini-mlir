"""HORIZONTAL_BOUNDARY_BATCH: packed, batched horizontal-convolution boundary columns.

The functional model below executes the effect stream of the complete
horizontal lowering (interior panels plus boundary columns) on host integers,
checks the exact integer convolution, single coverage of every output, and the
completion laws the route relies on (no operand read before a completion
after its write, no operand rewrite before a completion after its read,
private disjoint accumulator use, admitted compute pairs per epoch).
"""

import copy
import operator
from dataclasses import replace

import numpy as np
import pytest

from backend import isa
from backend.context import EmissionContext
from backend.conv_boundary_columns import (
    BoundaryPlan, emit_boundary_columns, plan_boundary_columns, vertical_bands, _Integers,
)
from backend.conv_flattened_rows import _boundary_plan, _emit_complete, _epoch, _prepare, lower


def override(monkeypatch, **values):
    from merlin.compile import tuning_knobs
    original = tuning_knobs.knob

    def knob(name, **kwargs):
        if name in values:
            return values[name]
        return original(name, **kwargs)
    monkeypatch.setattr(tuning_knobs, 'knob', knob)


def fixture(*, batch=1, height=20, width=40, ci=3, co=20, kernel=(3, 3), stride=(1, 1),
            pad=(1, 1, 1, 1), dilation=(1, 1), bias=True):
    kh, kw = kernel
    oh = (height + pad[0] + pad[2] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (width + pad[1] + pad[3] - kw) // stride[1] + 1
    attrs = dict(kernel=[kh, kw, ci, co], stride=list(stride), padding=list(pad),
                 dilation=list(dilation), output_dtype='i8', acc_scale=0.25,
                 epilogue=(['bias_add'] if bias else []) + ['acc_scale', 'relu'], layout='nhwc')
    tensors = dict(X=dict(shape=[batch, height, width, ci], dtype='i8', role='input'),
                   W=dict(shape=[kh * kw * ci, co], dtype='i8', role='weight'),
                   Y=dict(shape=[batch * oh * ow, co], dtype='i8', role='output'))
    if bias:
        attrs['bias'] = 'B'
        tensors['B'] = dict(shape=[co], dtype='i32', role='bias')
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  *[dict(tensor=n, access='read') for n in ('X', 'W', *(['B'] if bias else []))],
                  dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb), attrs


class Integers:
    def op(self, name, a, b, dtype='i64'):
        return {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul,
                'udiv': operator.floordiv, 'urem': operator.mod, 'and': operator.and_}[name](a, b)

    def cmp(self, name, a, b):
        if name in ('ult', 'ule'):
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


SHAPES = [
    dict(height=40, width=40, kernel=(7, 7), stride=(2, 2), pad=(3, 3, 3, 3), co=64),
    dict(),
    dict(bias=False),
    dict(batch=2, height=19, width=37, co=40),
    dict(height=21, width=36, ci=4, kernel=(5, 5), pad=(2, 1, 2, 3), co=18),
    dict(height=24, width=40, kernel=(3, 5), stride=(2, 1), pad=(1, 2, 0, 2), dilation=(2, 1), co=16),
    dict(height=17, width=34, kernel=(1, 3), pad=(0, 1, 0, 1), co=24, bias=False),
]


def simulate(prepared, boundary, *, seed=11):
    p = prepared.original
    w = p.window
    batch, h, width, ci = w.input_shape
    kh, kw = w.kernel
    co = p.output_channels
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    bias_name = prepared.attributes.get('bias')
    rng = np.random.default_rng(seed)
    image = rng.integers(-128, 128, (batch, h, width, ci)).astype(np.int64)
    weights = rng.integers(-128, 128, (kh * kw * ci, co)).astype(np.int64)
    bias = rng.integers(-5000, 5000, co).astype(np.int64) if bias_name else np.zeros(co, np.int64)
    poison = 1 << 40
    sp = np.full((isa.SPAD_ROWS, 16), poison, dtype=np.int64)
    acc = np.full((isa.ACC_ROWS, 16), poison, dtype=np.int64)
    out = np.full((pixels, co), poison, dtype=np.int64)
    written = np.zeros((pixels, co), dtype=int)
    epoch_state = dict(write=set(), read=set(), init=set(), product=set(), store=set(), pairs=0)
    events = dict(load_input=0, load_weight=0, compute=0, store=0, initialize_bias=0, complete=0,
                  max_pairs=0)
    flat = image.reshape(-1)

    def spad(rows, local):
        return set(range(local, local + rows))

    def lower(kind, f):
        events[kind] += 1
        if kind == 'load_input':
            rows = set()
            for c in range(f['columns']):
                block = f['local_row'] + (c // 16) * 16
                rows |= spad(f['rows'], block)
                for r in range(f['rows']):
                    sp[block + r, c % 16] = 0 if f['zero'] else flat[
                        f['first_element'] + r * f['row_stride_elements'] + c]
            assert not rows & epoch_state['read'], 'input rewritten before its consumer completed'
            assert not rows & epoch_state['write'], 'input rows written twice in one epoch'
            epoch_state['write'] |= rows
        elif kind == 'load_weight':
            rows = spad(f['rows'], f['local_row'])
            assert f['columns'] <= 16
            assert not rows & epoch_state['read']
            for r in range(f['rows']):
                sp[f['local_row'] + r, :f['columns']] = weights[f['reduction_row'] + r,
                                                                f['output_column']:f['output_column'] + f['columns']]
            epoch_state['write'] |= rows
        elif kind == 'initialize_bias':
            rows = spad(f['rows'], f['accumulator_row'])
            assert not rows & (epoch_state['product'] | epoch_state['store'])
            acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']] = \
                bias[f['output_column']:f['output_column'] + f['columns']]
            epoch_state['init'] |= rows
        elif kind == 'compute':
            lhs = spad(f['rows'], f['lhs_row'])
            rhs = spad(f['depth'], f['rhs_row'])
            accs = spad(f['rows'], f['accumulator_row'])
            assert not (lhs | rhs) & epoch_state['write'], 'operand read before its load completed'
            assert not accs & (epoch_state['init'] | epoch_state['store'])
            a = sp[f['lhs_row']:f['lhs_row'] + f['rows'], :f['depth']]
            b = sp[f['rhs_row']:f['rhs_row'] + f['depth'], :f['columns']]
            assert (np.abs(a) < 256).all() and (np.abs(b) < 256).all(), 'read an unwritten operand row'
            value = a @ b
            target = acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']]
            if f['first_reduction'] and not f['bias']:
                target[...] = value
            else:
                assert (np.abs(target) < poison // 2).all(), 'accumulated into an unseeded tile'
                target += value
            epoch_state['read'] |= lhs | rhs
            epoch_state['product'] |= accs
            epoch_state['pairs'] += 1
        elif kind == 'store':
            rows = spad(f['rows'], f['accumulator_row'])
            assert not rows & epoch_state['init']
            pitch = f.get('output_row_stride', 1)
            for r in range(f['rows']):
                for c in range(f['columns']):
                    pixel = f['output_row'] + r * pitch
                    out[pixel, f['output_column'] + c] = acc[f['accumulator_row'] + r, c]
                    written[pixel, f['output_column'] + c] += 1
            epoch_state['store'] |= rows
        else:
            raise AssertionError(kind)

    def complete(kind, fields):
        events['complete'] += 1
        events['max_pairs'] = max(events['max_pairs'], epoch_state['pairs'])
        for key in ('write', 'read', 'init', 'product', 'store'):
            epoch_state[key] = set()
        epoch_state['pairs'] = 0

    receipt = _emit_complete(prepared, Integers(), lower, complete, boundary=boundary)
    complete('final', {})
    pt, pl, pb, pr = w.padding
    padded = np.pad(image, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    sh, sw = w.stride
    dh = w.dilation[0]
    expected = np.zeros((batch, oh, ow, co), dtype=np.int64) + bias
    kernel = weights.reshape(kh, kw, ci, co)
    for y in range(kh):
        for x in range(kw):
            expected += padded[:, y * dh:y * dh + oh * sh:sh, x:x + ow * sw:sw][:, :oh, :ow] @ kernel[y, x]
    assert (written == 1).all()
    assert np.array_equal(out, expected.reshape(pixels, co))
    return receipt, events


@pytest.mark.parametrize('shape', SHAPES)
def test_packed_boundary_is_exact_and_respects_completion_laws(monkeypatch, shape):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity')
    ctx, attrs = fixture(**shape)
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs)
    assert prepared is not None
    plan, epoch = _boundary_plan(prepared)
    assert plan is not None
    _, incumbent = simulate(prepared, None)
    receipt, batched = simulate(prepared, (plan, epoch))
    assert batched['max_pairs'] <= epoch.max_compute_pairs
    assert batched['complete'] < incumbent['complete']
    assert batched['compute'] < incumbent['compute']
    assert receipt['boundary_batch']['schema'] == 'backend.horizontal_boundary_columns.v1'
    # Each boundary column uses exactly its in-bounds kernel-x interval.
    sw, pl, width = prepared.original.window.stride[1], prepared.original.window.padding[1], \
        prepared.original.window.input_shape[2]
    for column in plan.columns:
        valid = [kx for kx in range(attrs['kernel'][1]) if 0 <= column.output_x * sw - pl + kx < width]
        assert column.kernel_x == (valid[0], valid[-1] + 1)


def test_stem_geometry_packs_valid_taps_and_bounds_groups(monkeypatch):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity')
    ctx, attrs = fixture(height=224, width=224, kernel=(7, 7), stride=(2, 2), pad=(3, 3, 3, 3), co=64)
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs)
    plan, epoch = _boundary_plan(prepared)
    assert [c.output_x for c in plan.columns] == [0, 1, 111]
    assert [c.kernel_x for c in plan.columns] == [(3, 7), (1, 7), (0, 5)]
    assert [c.lanes for c in plan.columns] == [12, 18, 15]
    assert [plan.slots(c) for c in plan.columns] == [7, 14, 7]
    for column in plan.columns:
        assert len(column.column_panels) == 1
        assert plan.group_pairs(column, column.column_panels[0], column.row_tiles) <= epoch.max_compute_pairs
    assert [c.row_tiles for c in plan.columns] == [7, 4, 7]


def test_verification_rejects_forged_plans(monkeypatch):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity')
    ctx, attrs = fixture(height=40, width=40, kernel=(7, 7), stride=(2, 2), pad=(3, 3, 3, 3), co=64)
    plan, _ = _boundary_plan(_prepare(ctx, 'X', 'W', 'Y', attrs))
    column = plan.columns[0]
    forged = [
        replace(column, kernel_x=(column.kernel_x[0] - 1, column.kernel_x[1])),  # reads padding
        replace(column, kernel_x=(column.kernel_x[0] + 1, column.kernel_x[1])),  # drops a tap
        replace(column, input_x=column.input_x + 1),
        replace(column, chunks=column.chunks + 1),
        replace(column, row_tiles=100),
        replace(column, column_panels=(column.column_panels[0][1:],)),
    ]
    for bad in forged:
        with pytest.raises(ValueError):
            replace(plan, columns=(bad, *plan.columns[1:])).verify()
    with pytest.raises(ValueError):
        replace(plan, max_compute_pairs=2).verify()
    with pytest.raises(ValueError):
        emit_boundary_columns(object(), Integers(), None, None)


def test_vertical_bands_partition_padding_rows():
    from merlin.compile.scheduling.window_transfer import Window2D
    window = Window2D((1, 9, 9, 3), (5, 3), (3, 1), (2, 1), (4, 1, 6, 1))
    oh = window.output_spatial[0]
    for first in range(oh):
        for rows in range(1, oh - first + 1):
            for ky in range(5):
                vy, prefix, end = vertical_bands(_Integers(), window, first, rows, ky)
                inside = [0 <= (first + m) * 3 + 2 * ky - 4 < 9 for m in range(rows)]
                assert inside == [prefix <= m < end for m in range(rows)]


def test_planner_declines_columns_without_valid_taps():
    from merlin.compile.scheduling.window_transfer import Window2D
    window = Window2D((1, 8, 3, 3), (3, 3), (1, 1), (1, 1), (1, 3, 1, 3))
    plan = plan_boundary_columns(window, 16, ((0, 16),), (1,), bias=True, max_compute_pairs=64)
    assert plan.columns[0].kernel_x == (2, 3) and plan.columns[0].lanes == 3
    # Output column 0 reads only padding: no product exists, keep the incumbent.
    assert plan_boundary_columns(window, 16, ((0, 16),), (0, 1), bias=True, max_compute_pairs=64) is None
    assert plan_boundary_columns(window, 16, ((0, 16),), (), bias=True, max_compute_pairs=64) is None
    # An epoch budget below one row tile of products keeps the incumbent.
    assert plan_boundary_columns(window, 16, ((0, 16),), (1,), bias=True, max_compute_pairs=2) is None


def test_default_keeps_incumbent_and_on_records_packing(monkeypatch):
    results = {}
    for choice in ('off', 'on'):
        override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity', HORIZONTAL_GROUPED_STORES='on',
                 HORIZONTAL_BOUNDARY_BATCH=choice)
        ctx, attrs = fixture(height=40, width=40, kernel=(7, 7), stride=(2, 2), pad=(3, 3, 3, 3), co=64)
        original = copy.deepcopy(attrs)
        receipt = lower(ctx, 'X', 'W', 'Y', attrs)
        ctx.finish()
        assert attrs == original
        results[choice] = (receipt,)
    assert 'boundary_batch' not in results['off'][0]
    assert results['on'][0]['boundary_batch']['mechanism'] == 'batched_packed_boundary_columns'
    columns = results['on'][0]['boundary_batch']['columns']
    assert [c['reduction_tiles'] for c in columns] == [7, 14, 7]
    assert results['on'][0]['boundary_batch']['original_tap_tiles'] == 49


def test_knob_is_declared_with_incumbent_default():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    declared = json.loads((root / 'TUNING_KNOBS.json').read_text())['knobs']['HORIZONTAL_BOUNDARY_BATCH']
    assert declared['values'] == ['off', 'on']
    assert json.loads((root / 'tuning.json').read_text())['HORIZONTAL_BOUNDARY_BATCH'] == 'off'


@pytest.mark.parametrize('dropped', ['vertical_boundary_group_ready', 'vertical_boundary_group_last_use'])
def test_functional_model_detects_a_missing_completion(monkeypatch, dropped):
    import backend.conv_boundary_columns as boundary
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity')
    ctx, attrs = fixture(height=40, width=40, kernel=(7, 7), stride=(2, 2), pad=(3, 3, 3, 3), co=64)
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs)
    plan, epoch = _boundary_plan(prepared)
    original = boundary.emit_boundary_columns

    def mutated(plan, builder, lower, complete, **kwargs):
        def filtered(kind, fields):
            if kind != dropped:
                complete(kind, fields)
        return original(plan, builder, lower, filtered, **kwargs)
    monkeypatch.setattr(boundary, 'emit_boundary_columns', mutated)
    with pytest.raises(AssertionError):
        simulate(prepared, (plan, epoch))
