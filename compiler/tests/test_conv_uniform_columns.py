"""Keep exact column-scale configurations on full spatial producer tiles."""

import copy
import struct

import pytest

from backend.context import EmissionContext
from backend.conv import lower_conv
from backend.conv_spatial_panels import _prepare
from backend.dense_uniform_columns import prove_uniform_column_panels


def fixture(*, channels=35, input_channels=3, relu=True, bias=True):
    scales = [0.5] * min(16, channels) + [0.25] * min(16, max(0, channels - 16))
    scales += [0.125] * max(0, channels - len(scales))
    attrs = dict(kernel=[3, 3, input_channels, channels], stride=[1, 1],
                 padding=[1, 1, 1, 1], output_dtype='i8',
                 epilogue=(['bias_add'] if bias else []) + ['acc_scale'] + (['relu'] if relu else []),
                 acc_scale_by_column=scales, conv_uniform_column_panels='direct')
    tensors = dict(
        X=dict(shape=[1, 5, 7, input_channels], dtype='i8', role='input'),
        W=dict(shape=[9 * input_channels, channels], dtype='i8', role='weight'),
        Y=dict(shape=[35, channels], dtype='i8', role='output'))
    if bias:
        attrs['bias'] = 'B'
        tensors['B'] = dict(shape=[channels], dtype='i32', role='bias')
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  *[dict(tensor=n, access='read') for n in ('X', 'W', *(['B'] if bias else []))],
                  dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb), attrs


@pytest.mark.parametrize('channels', [17, 32, 35, 64, 529])
@pytest.mark.parametrize('relu,bias', [(False, False), (True, True)])
def test_direct_panels_keep_original_scale_words_and_no_full_raw_storage(channels, relu, bias):
    ctx, attrs = fixture(channels=channels, relu=relu, bias=bias)
    original = copy.deepcopy(attrs)
    receipt = lower_conv(ctx, 'X', 'W', 'Y', attrs)
    ctx.finish()  # Also verify the actual emitted LLVM dialect program.
    assert receipt['column_readout']['route'] == 'resident_uniform_panels'
    assert receipt['column_readout']['raw_storage_bytes'] == 0
    assert receipt['column_readout']['raw_reload_bytes'] == 0
    assert receipt['column_readout']['output_bytes'] == 35 * channels
    assert not any(name.startswith('_conv_column_raw_') for name in ctx.tensors)
    assert attrs == original
    proof = prove_uniform_column_panels(channels, attrs)
    assert [(start, width) for start, width, _ in proof.tiles] == [
        (start, min(16, channels - start)) for start in range(0, channels, 16)]
    for start, width, command in proof.tiles:
        bits = [struct.unpack('<I', struct.pack('<f', v))[0]
                for v in attrs['acc_scale_by_column'][start:start + width]]
        assert len(set(bits)) == 1
        assert command[2] >> 32 == bits[0]
        assert command[2] & 0xffffffff == channels


def test_unequal_lanes_keep_original_reload_route():
    ctx, attrs = fixture()
    attrs['acc_scale_by_column'][3] = 0.375
    assert prove_uniform_column_panels(35, attrs) is None
    receipt = lower_conv(ctx, 'X', 'W', 'Y', attrs)
    ctx.finish()
    assert receipt['column_readout']['route'] == 'raw_reload'
    assert receipt['column_readout']['raw_storage_bytes'] == 4 * 35 * 35


def test_spatial_admission_rejects_stale_proof_and_input_output_alias():
    ctx, attrs = fixture()
    proof = prove_uniform_column_panels(35, attrs)
    assert _prepare(ctx, 'X', 'W', 'Y', attrs, allow_wide=True, uniform_columns=proof)
    changed = copy.deepcopy(attrs)
    changed['acc_scale_by_column'][16] = 0.75
    assert _prepare(ctx, 'X', 'W', 'Y', changed, allow_wide=True, uniform_columns=proof) is None
    ctx.buffers['Y'] = ctx.buffers['X']
    assert _prepare(ctx, 'X', 'W', 'Y', attrs, allow_wide=True, uniform_columns=proof) is None


def test_batch_stride_dilation_and_input_channel_tail():
    ctx, attrs = fixture(channels=33, input_channels=17)
    ctx.tensors['X']['shape'] = [2, 5, 7, 17]
    attrs.update(stride=[2, 2], dilation=[2, 2])
    ctx.tensors['Y']['shape'] = [12, 33]
    result = lower_conv(ctx, 'X', 'W', 'Y', attrs)
    ctx.finish()
    assert result['column_readout']['route'] == 'resident_uniform_panels'
    assert result['column_readout']['output_bytes'] == 12 * 33
