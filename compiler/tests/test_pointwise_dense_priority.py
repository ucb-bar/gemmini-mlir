"""POINTWISE_DENSE_PRIORITY routes 1x1 sources by primitive row occupancy."""

import pytest

from backend.compiler import compile_buffer
from backend.context import EmissionContext
from backend.pointwise import pointwise_row_occupancy, prefers_pointwise_dense


def override(monkeypatch, **values):
    from merlin.compile import tuning_knobs
    original = tuning_knobs.knob
    def knob(name, **kwargs):
        if name in values:
            return values[name]
        return original(name, **kwargs)
    monkeypatch.setattr(tuning_knobs, 'knob', knob)


def program(height, width, ci, co, *, stride=(1, 1), padding=(0, 0, 0, 0)):
    oh = (height + padding[0] + padding[2] - 1) // stride[0] + 1
    ow = (width + padding[1] + padding[3] - 1) // stride[1] + 1
    attrs = dict(kernel=[1, 1, ci, co], stride=list(stride), padding=list(padding), dilation=[1, 1],
                 epilogue=['bias_add', 'acc_scale', 'relu'], output_dtype='i8', acc_scale=0.0078125,
                 bias='B', layout='nhwc')
    tensors = {'W': dict(shape=[ci, co], dtype='i8', role='weight'),
               'A': dict(shape=[1, height, width, ci], dtype='i8', role='input'),
               'B': dict(shape=[co], dtype='i32', role='bias'),
               'Y': dict(shape=[oh * ow, co], dtype='i8', role='output')}
    commands = [dict(opcode='RES_PACK', operands=dict(src='W', dst='R'), attributes=dict(layout='packed_conv_rhs')),
                dict(opcode='CONV2D', operands=dict(ifm='A', weight='R', dst='Y'), attributes=attrs),
                dict(opcode='EVICT', operands=dict(handle='R'), attributes={})]
    return dict(abi_version='0.1', target='gemmini', tensors=tensors, commands=commands), attrs


@pytest.mark.parametrize('height,width,expected', [
    (7, 7, (7, 4)), (14, 14, (14, 13)), (16, 16, (16, 16)), (28, 28, (56, 49)), (3, 5, (3, 1)),
])
def test_occupancy_counts_output_row_bounded_tiles(height, width, expected):
    cb, attrs = program(height, width, 32, 32)
    ctx = EmissionContext(cb)
    assert pointwise_row_occupancy(ctx, 'A', attrs) == expected
    assert prefers_pointwise_dense(ctx, 'A', 'W', 'Y', attrs) == (expected[1] < expected[0])


@pytest.mark.parametrize('change', [dict(stride=(2, 2)), dict(padding=(1, 1, 1, 1))])
def test_strided_or_padded_sources_are_not_dense_views(change):
    cb, attrs = program(14, 14, 32, 32, **change)
    ctx = EmissionContext(cb)
    assert not prefers_pointwise_dense(ctx, 'A', 'W', 'Y', attrs)


def lowering(cb):
    out, _ = compile_buffer(cb)
    return out['params'].get('compiler_lowering', {})


def test_priority_off_keeps_channel_phases(monkeypatch):
    # Large weights: full RHS residency fails, so channel phases admit first.
    override(monkeypatch, POINTWISE_DENSE='on', CONV_CHANNEL_PHASES='on',
             CONV_INPUT_RETENTION='reduction_epochs', POINTWISE_DENSE_PRIORITY='off')
    cb, _ = program(7, 7, 512, 2048)
    low = lowering(cb)
    assert 'convolution_channel_phases' in low
    assert 'pointwise_dense_priority' not in low


def test_priority_routes_short_rows_to_dense_view(monkeypatch):
    override(monkeypatch, POINTWISE_DENSE='on', CONV_CHANNEL_PHASES='on',
             CONV_INPUT_RETENTION='reduction_epochs', POINTWISE_DENSE_PRIORITY='on')
    cb, _ = program(7, 7, 512, 2048)
    low = lowering(cb)
    assert 'convolution_channel_phases' not in low
    [choice] = low['pointwise_dense_priority']
    assert choice['passes'] == dict(convolution=7, dense=4)
    assert choice['source_view'] == [49, 512, 2048]
    [view] = low['pointwise_dense_views']
    assert view['source_buffers'] == dict(input='A', weights='W', output='Y')


def test_priority_requires_pointwise_dense(monkeypatch):
    override(monkeypatch, POINTWISE_DENSE='off', CONV_CHANNEL_PHASES='on',
             CONV_INPUT_RETENTION='reduction_epochs', POINTWISE_DENSE_PRIORITY='on')
    cb, _ = program(7, 7, 512, 2048)
    assert 'pointwise_dense_priority' not in lowering(cb)


def test_full_width_rows_keep_incumbent(monkeypatch):
    override(monkeypatch, POINTWISE_DENSE='on', CONV_CHANNEL_PHASES='on',
             CONV_INPUT_RETENTION='reduction_epochs', POINTWISE_DENSE_PRIORITY='on')
    cb, _ = program(16, 16, 512, 2048)
    assert 'pointwise_dense_priority' not in lowering(cb)
