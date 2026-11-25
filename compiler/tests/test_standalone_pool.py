"""Standalone pooling must preserve its numerical and storage contract."""

import copy

import pytest

from backend.context import EmissionContext
from backend.pooling import lower_standalone_pool


def fixture():
    cb = dict(abi_version='0.1', target='gemmini', tensors={
        'X': dict(shape=[1, 5, 7, 17], dtype='i8', role='input'),
        'Y': dict(shape=[1, 5, 7, 17], dtype='i8', role='output')},
        kernel_abi=dict(kind='whole_program', args=[dict(tensor='X', access='read'),
            dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    attrs = dict(pool_in_dims=[5, 7], pool_size=[3, 3], pool_stride=[1, 1],
                 pool_padding=[1, 1, 1, 1], pool_pad_value=-128, output_dtype='i8',
                 epilogue=['acc_scale', 'maxpool'], acc_scale=0.5)
    return EmissionContext(cb), attrs


@pytest.mark.parametrize('gain', [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize('stripes', ['off', 'on'])
def test_verified_llvm_and_identity_storage(gain, stripes, monkeypatch):
    from merlin.compile import tuning_knobs
    # Every on/off knob follows ``stripes``; the non-Boolean epoch ordering keeps its default.
    monkeypatch.setattr(tuning_knobs, 'knob', lambda name, *args, **kwargs:
                        kwargs['default'] if name == 'ELEMENTWISE_ORDERING' else stripes)
    ctx, attrs = fixture()
    attrs['acc_scale'] = gain
    original = copy.deepcopy(attrs)
    lower_standalone_pool(ctx, 'X', 'Y', attrs)
    ctx.finish()
    assert attrs == original
    assert len([n for n in ctx.tensors if n.startswith('_pool_grid_')]) == int(gain != 1.0)


@pytest.mark.parametrize('change', [
    {'epilogue': ['maxpool']}, {'epilogue': ['maxpool', 'acc_scale']},
    {'epilogue': ['acc_scale', 'relu', 'maxpool']}, {'acc_scale': -1.0},
    {'acc_scale': float('nan')}, {'acc_scale': float('inf')},
    {'acc_scale_by_column': [0.5]}, {'output_dtype': 'i32'},
    {'layout': 'nchw'}, {'bias': 'B'}, {'requant_shift': 1},
])
def test_unsupported_numerics_refuse_before_emission(change):
    ctx, attrs = fixture()
    attrs.update(change)
    with pytest.raises(ValueError):
        lower_standalone_pool(ctx, 'X', 'Y', attrs)
    assert not ctx.emitted


@pytest.mark.parametrize('key', ['epilogue', 'acc_scale', 'output_dtype'])
def test_missing_contract_refuses(key):
    ctx, attrs = fixture()
    del attrs[key]
    with pytest.raises(ValueError):
        lower_standalone_pool(ctx, 'X', 'Y', attrs)
    assert not ctx.emitted


@pytest.mark.parametrize('key,value', [('layout', 'nchw'), ('offset', 0),
    ('strides', [595, 119, 17, 1]), ('byte_strides', [595, 119, 17, 1]), ('physical_view', {})])
def test_unsupported_storage_refuses_before_conversion(key, value):
    ctx, attrs = fixture()
    ctx.tensors['X'][key] = value
    with pytest.raises(ValueError):
        lower_standalone_pool(ctx, 'X', 'Y', attrs)
    assert not ctx.emitted


def test_aliased_input_output_refuses():
    ctx, attrs = fixture()
    ctx.buffers['Y'] = ctx.buffers['X']
    with pytest.raises(ValueError):
        lower_standalone_pool(ctx, 'X', 'Y', attrs)
    assert not ctx.emitted
