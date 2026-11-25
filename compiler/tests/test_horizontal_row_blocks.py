"""HORIZONTAL_ROW_BLOCKS and HORIZONTAL_GROUPED_STORES keep the incumbent by default."""

import copy

import pytest

from backend import isa
from backend.context import EmissionContext
from backend.conv_flattened_rows import _epoch, _prepare, lower


def override(monkeypatch, **values):
    from merlin.compile import tuning_knobs
    original = tuning_knobs.knob
    def knob(name, **kwargs):
        if name in values:
            return values[name]
        return original(name, **kwargs)
    monkeypatch.setattr(tuning_knobs, 'knob', knob)


def fixture(*, height=20, width=40, ci=3, co=20, kernel=3, stride=1, pad=1, bias=True):
    oh = (height + 2 * pad - kernel) // stride + 1
    ow = (width + 2 * pad - kernel) // stride + 1
    attrs = dict(kernel=[kernel, kernel, ci, co], stride=[stride, stride], padding=[pad] * 4,
                 dilation=[1, 1], output_dtype='i8', acc_scale=0.25,
                 epilogue=(['bias_add'] if bias else []) + ['acc_scale', 'relu'], layout='nhwc')
    tensors = dict(X=dict(shape=[1, height, width, ci], dtype='i8', role='input'),
                   W=dict(shape=[kernel * kernel * ci, co], dtype='i8', role='weight'),
                   Y=dict(shape=[oh * ow, co], dtype='i8', role='output'))
    if bias:
        attrs['bias'] = 'B'
        tensors['B'] = dict(shape=[co], dtype='i32', role='bias')
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  *[dict(tensor=n, access='read') for n in ('X', 'W', *(['B'] if bias else []))],
                  dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb), attrs


def emitted(ctx, funct):
    return ctx.emitted.count(funct)


def test_default_keeps_one_row_block(monkeypatch):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='1', HORIZONTAL_GROUPED_STORES='off')
    ctx, attrs = fixture()
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs)
    assert prepared.panels.row_blocks == 1
    receipt = lower(ctx, 'X', 'W', 'Y', attrs)
    ctx.finish()
    assert 'row_block_selection' not in receipt and 'grouped_stores' not in receipt


@pytest.mark.parametrize('shape', [dict(), dict(bias=False), dict(height=9, width=33, co=40),
                                   dict(height=40, width=40, kernel=7, stride=2, pad=3, co=64)])
def test_capacity_row_blocks_respect_planner_and_epoch(monkeypatch, shape):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity', HORIZONTAL_GROUPED_STORES='off')
    ctx, attrs = fixture(**shape)
    original = copy.deepcopy(attrs)
    panels = _prepare(ctx, 'X', 'W', 'Y', attrs).panels
    epoch, _ = _epoch(panels)
    per_block = panels.reduction_tiles * len(panels.column_intervals)
    assert panels.row_blocks > 1
    assert panels.row_blocks * per_block <= epoch.max_compute_pairs
    assert panels.row_blocks == min(epoch.max_compute_pairs // per_block,
        isa.ACC_ROWS // (len(panels.column_intervals) * isa.DIM),
        isa.SPAD_ROWS // (panels.reduction_tiles * isa.DIM) - len(panels.column_intervals),
        -(-panels.source.window.input_shape[0] * panels.source.window.output_spatial[0]
          * panels.source.window.output_spatial[1] // isa.DIM))
    assert panels.accumulator_rows <= isa.ACC_ROWS and panels.operand_rows <= isa.SPAD_ROWS
    receipt = lower(ctx, 'X', 'W', 'Y', attrs)
    ctx.finish()
    assert attrs == original
    assert receipt['row_block_selection']['row_blocks'] == panels.row_blocks
    assert receipt['row_blocks'] == panels.row_blocks


def test_capacity_reduces_group_drains(monkeypatch):
    counts = {}
    for choice in ('1', 'capacity'):
        override(monkeypatch, HORIZONTAL_ROW_BLOCKS=choice, HORIZONTAL_GROUPED_STORES='off')
        ctx, attrs = fixture()
        lower(ctx, 'X', 'W', 'Y', attrs)
        ctx.finish()
        counts[choice] = (emitted(ctx, isa.FUNCT['compute_preloaded']), emitted(ctx, isa.FUNCT['mvout']))
    # Static code expands per row block; every original store remains.
    assert counts['capacity'][0] > counts['1'][0]


def test_grouped_stores_hold_one_configuration_per_group(monkeypatch):
    results = {}
    for grouped in ('off', 'on'):
        override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity', HORIZONTAL_GROUPED_STORES=grouped)
        ctx, attrs = fixture()
        receipt = lower(ctx, 'X', 'W', 'Y', attrs)
        ctx.finish()
        stores = emitted(ctx, isa.FUNCT['mvout'])
        configs = emitted(ctx, isa.FUNCT['config'])
        results[grouped] = (stores, configs, receipt)
    (stores_off, configs_off, _), (stores_on, configs_on, receipt) = results['off'], results['on']
    assert stores_on == stores_off  # every original store retained
    assert configs_on < configs_off
    grouped = receipt['grouped_stores']
    assert grouped['static_stores'] == stores_on
    assert 0 < grouped['static_store_groups'] < grouped['static_stores']


def test_grouped_stores_reject_mixed_column_scales(monkeypatch):
    override(monkeypatch, HORIZONTAL_ROW_BLOCKS='capacity', HORIZONTAL_GROUPED_STORES='on')
    ctx, attrs = fixture()
    attrs['acc_scale_by_column'] = [0.25] * 19 + [0.5]
    assert lower(ctx, 'X', 'W', 'Y', attrs) is False
    assert not ctx.emitted
