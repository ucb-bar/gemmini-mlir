"""POINTWISE_STRIDED_GATHER: strided 1x1 convolution as a gathered dense GEMM."""

import numpy as np
import pytest

from backend import isa
from backend.compiler import compile_buffer
from backend.context import EmissionContext
from backend.pointwise_gather import (IntIndex, LLVMIndex, StridedRowGather, can_lower_strided_gather,
                                      prefers_strided_gather, verify_loads)


def override(monkeypatch, **values):
    from merlin.compile import tuning_knobs
    original = tuning_knobs.knob
    def knob(name, **kwargs):
        if name in values:
            return values[name]
        return original(name, **kwargs)
    monkeypatch.setattr(tuning_knobs, 'knob', knob)


def program(height, width, ci, co, *, batch=1, stride=(2, 2), padding=(0, 0, 0, 0), kernel=(1, 1),
            bias=True, scales=None):
    oh = (height + padding[0] + padding[2] - kernel[0]) // stride[0] + 1
    ow = (width + padding[1] + padding[3] - kernel[1]) // stride[1] + 1
    attrs = dict(kernel=[*kernel, ci, co], stride=list(stride), padding=list(padding), dilation=[1, 1],
                 epilogue=(['bias_add'] if bias else []) + ['acc_scale', 'relu'], output_dtype='i8',
                 acc_scale=0.0078125, layout='nhwc')
    if bias:
        attrs['bias'] = 'B'
    if scales is not None:
        attrs['acc_scale_by_column'] = scales
    tensors = {'W': dict(shape=[kernel[0] * kernel[1] * ci, co], dtype='i8', role='weight'),
               'A': dict(shape=[batch, height, width, ci], dtype='i8', role='input'),
               'Y': dict(shape=[batch * oh * ow, co], dtype='i8', role='output')}
    if bias:
        tensors['B'] = dict(shape=[co], dtype='i32', role='bias')
    commands = [dict(opcode='RES_PACK', operands=dict(src='W', dst='R'), attributes=dict(layout='packed_conv_rhs')),
                dict(opcode='CONV2D', operands=dict(ifm='A', weight='R', dst='Y'), attributes=attrs),
                dict(opcode='EVICT', operands=dict(handle='R'), attributes={})]
    return dict(abi_version='0.1', target='gemmini', tensors=tensors, commands=commands), attrs


SHAPES = [((1, 56, 56, 4), (2, 2)), ((1, 28, 28, 4), (2, 2)), ((1, 14, 14, 4), (2, 2)),
          ((2, 15, 15, 3), (2, 2)), ((1, 9, 10, 2), (3, 2)), ((1, 6, 16, 2), (1, 2)),
          ((3, 4, 8, 2), (1, 2)), ((1, 5, 33, 2), (2, 2)), ((2, 3, 3, 5), (2, 1))]


@pytest.mark.parametrize('shape,stride', SHAPES)
def test_projection_matches_strided_slice(shape, stride):
    view = StridedRowGather(shape, stride)
    index = np.arange(np.prod(shape)).reshape(shape)[:, ::stride[0], ::stride[1], :].reshape(-1, shape[-1])
    assert index.shape == (view.rows, view.channels)
    for row in range(view.rows):
        for column in (0, shape[-1] - 1):
            assert view.source_element(row, column) == index[row, column]


def test_period_widens_only_where_the_progression_is_exact():
    assert StridedRowGather((1, 56, 56, 4), (2, 2)).period == 28
    # stride (1,2) with even width: scanlines continue one progression.
    assert StridedRowGather((1, 6, 16, 2), (1, 2)).period == 6 * 8
    # ... and every image boundary too when H == OH*sh.
    assert StridedRowGather((3, 4, 8, 2), (1, 2)).period == 3 * 4 * 4
    # odd width breaks the scanline progression.
    assert StridedRowGather((1, 6, 15, 2), (1, 2)).period == 8
    assert StridedRowGather((1, 56, 56, 4), (2, 2)).max_runs() == 2
    assert StridedRowGather((1, 14, 14, 4), (2, 2)).max_runs() == 4
    assert StridedRowGather((1, 6, 16, 2), (1, 2)).max_runs() == 1


@pytest.mark.parametrize('shape,stride', SHAPES)
def test_every_tile_origin_and_extent_is_exact(shape, stride):
    view = StridedRowGather(shape, stride)
    loads = [(row, column, rows, cols, 0)
             for row in range(view.rows) for rows in range(1, min(isa.DIM, view.rows - row) + 1)
             for column, cols in ((0, view.channels), (view.channels - 1, 1))]
    report = verify_loads(view, loads, view.channels)
    assert report['distinct_loads'] == len(loads)
    assert max(map(int, report['runs_per_load_histogram'])) <= view.max_runs()


def test_wrong_period_is_detected():
    class Broken(StridedRowGather):
        @property
        def period(self):
            return 2 * super().period
    view = Broken((1, 14, 14, 4), (2, 2))
    with pytest.raises(ValueError, match='source coordinate'):
        verify_loads(view, [(0, 0, isa.DIM, 4, 0)], 4)


def test_loads_outside_the_sampled_matrix_are_refused():
    view = StridedRowGather((1, 14, 14, 4), (2, 2))
    with pytest.raises(ValueError, match='outside'):
        verify_loads(view, [(48, 0, 2, 4, 0)], 4)
    with pytest.raises(ValueError, match='outside'):
        verify_loads(view, [(0, 2, isa.DIM, 4, 0)], 4)


def test_llvm_index_folds_like_the_verification_replay():
    from merlin.llvmlower.host_builder import FnBuilder
    view = StridedRowGather((1, 14, 14, 4), (2, 2))
    for row in range(0, view.rows, isa.DIM):
        rows = min(isa.DIM, view.rows - row)
        concrete, folded = [], []
        view.emit_load(IntIndex(), row, rows, 3, 7, lambda *run: concrete.append(run))
        view.emit_load(LLVMIndex(FnBuilder([])), row, rows, 3, 7, lambda *run: folded.append(run))
        assert concrete == folded and all(type(v) is int for run in folded for v in run)


def test_admission():
    for change, admitted in ((dict(), True), (dict(stride=(1, 1)), False), (dict(padding=(0, 0, 1, 1)), False),
                             (dict(kernel=(3, 3)), False), (dict(stride=(3, 1)), True),
                             (dict(scales=[0.5, 0.25] * 16), False), (dict(scales=[0.5] * 32), True)):
        cb, attrs = program(14, 14, 32, 32, **change)
        ctx = EmissionContext(cb)
        assert can_lower_strided_gather(ctx, 'A', 'W', 'Y', attrs) is admitted, change


@pytest.mark.parametrize('height,width,preferred', [(56, 56, True), (28, 28, True), (14, 14, True),
                                                    (32, 32, False), (64, 64, False)])
def test_row_pass_rule(height, width, preferred):
    cb, attrs = program(height, width, 32, 32)
    assert prefers_strided_gather(EmissionContext(cb), 'A', 'W', 'Y', attrs) is preferred


def lowering(cb):
    out, artifact = compile_buffer(cb)
    return out['params'].get('compiler_lowering', {}), artifact


KNOBS = dict(POINTWISE_DENSE='on', CONV_CHANNEL_PHASES='on', CONV_INPUT_RETENTION='reduction_epochs',
             POINTWISE_DENSE_PRIORITY='on', DENSE_PIPELINE='capacity')


def test_off_keeps_incumbent(monkeypatch):
    override(monkeypatch, POINTWISE_STRIDED_GATHER='off', **KNOBS)
    cb, _ = program(14, 14, 128, 256)
    low, _ = lowering(cb)
    assert 'pointwise_strided_gather' not in low


def test_on_routes_strided_source_to_gathered_dense(monkeypatch):
    override(monkeypatch, POINTWISE_STRIDED_GATHER='on', **KNOBS)
    cb, _ = program(14, 14, 128, 256)
    low, artifact = lowering(cb)
    assert 'convolution_channel_phases' not in low and 'convolution_alternatives' not in low
    [choice] = low['pointwise_strided_gather_priority']
    assert choice['passes'] == dict(convolution=7, dense=4)
    [receipt] = low['pointwise_strided_gather']
    assert receipt['dimensions'] == [49, 128, 256]
    assert receipt['lhs_load_pitch_bytes'] == 2 * 128
    assert receipt['source_view']['period_rows'] == 7
    assert receipt['verification']['load_instances'] > 0
    assert receipt['dense_schedule']['lhs_gather'] == receipt['verification']
    assert 'llvm.inline_asm' in artifact


def test_verification_refusal_keeps_incumbent_bytes(monkeypatch):
    from backend import pointwise_gather
    override(monkeypatch, POINTWISE_STRIDED_GATHER='off', **KNOBS)
    cb, _ = program(14, 14, 128, 256)
    _, incumbent = lowering(cb)
    override(monkeypatch, POINTWISE_STRIDED_GATHER='on', **KNOBS)
    def refuse(*args, **kwargs):
        raise ValueError('mutated gather')
    monkeypatch.setattr(pointwise_gather, 'verify_loads', refuse)
    low, artifact = lowering(cb)
    assert 'pointwise_strided_gather' not in low
    assert low['pointwise_strided_gather_refusals'] == ['mutated gather']
    assert artifact == incumbent


def test_short_rows_without_pass_gain_keep_incumbent(monkeypatch):
    override(monkeypatch, POINTWISE_STRIDED_GATHER='on', **KNOBS)
    cb, _ = program(32, 32, 64, 64)
    low, _ = lowering(cb)
    assert 'pointwise_strided_gather' not in low
