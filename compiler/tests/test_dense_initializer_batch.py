"""Batched retained dense bias initialization behind DENSE_INITIALIZER_BATCH (F4a)."""

from dataclasses import replace

import pytest

import backend.dense_pipeline as dense_pipeline
from backend.context import EmissionContext
from backend.dense import _initializers_drained, _schedule, lower_dense
from merlin.compile.scheduling.dense_panel_pipeline import (
    DenseRetainedReductionAdmission, _verify_dense_epochs, verify_dense_retained_reduction,
)
from merlin.sched.ir import Call, Loop, evaluate, instances

DRAIN = 'merlin_dense_panel_drain'


@pytest.fixture
def batching(monkeypatch):
    dense_pipeline._retained_schedule.cache_clear()
    monkeypatch.setattr(dense_pipeline, '_initializer_batch_selection', lambda: 'on')
    yield
    dense_pipeline._retained_schedule.cache_clear()


def test_default_selection_keeps_current_behaviour():
    assert dense_pipeline._initializer_batch_selection() == 'off'


def _calls(kernel):
    return [(c.instr, tuple((k, evaluate(v, env)) for k, v in c.args))
            for c, env in instances(kernel) if c.instr != DRAIN]


def _initializer_epochs(kernel):
    found = []

    def walk(body):
        for statement in body:
            if type(statement) is not Loop:
                continue
            if statement.body and statement.body[-1] == Call(DRAIN, ()):
                inner = [c for c, _ in instances(replace(kernel, body=statement.body[:-1]))]
                if inner and all(c.instr == 'gemmini_bias_mvin' for c in inner):
                    found.append(len(inner))
            walk(statement.body)

    walk(kernel.body)
    return found


@pytest.mark.parametrize('shape,ready', [((200, 64, 100), False), ((200, 64, 100), True),
                                         ((37, 40, 70), True), ((256, 96, 64), True)])
def test_batches_cover_disjoint_block_tiles_and_keep_every_call(batching, shape, ready):
    m, k, n = shape
    batched, refusal = dense_pipeline._retained_schedule(m, k, n, True, False, False, 'wide',
                                                         ready_readout=ready)
    assert refusal is None
    receipt = batched.realization['initializer_batch']
    block = batched.realization['panel_geometry']['selected_block_tiles']
    assert receipt['applied'] and receipt['max_issued_initializations'] == block[0] * block[2]
    assert receipt['dynamic_epoch_drains_after'] < receipt['dynamic_epoch_drains_before']
    assert max(_initializer_epochs(batched.kernel)) <= block[0] * block[2]
    assert _initializers_drained(batched.kernel)
    dense_pipeline._retained_schedule.cache_clear()
    with pytest.MonkeyPatch.context() as off:
        off.setattr(dense_pipeline, '_initializer_batch_selection', lambda: 'off')
        original, _ = dense_pipeline._retained_schedule(m, k, n, True, False, False, 'wide',
                                                        ready_readout=ready)
    assert 'initializer_batch' not in original.realization
    assert set(_initializer_epochs(original.kernel)) == {1}
    # Identical data calls, operands and order; only completion boundaries move.
    assert _calls(original.kernel) == _calls(batched.kernel)
    assert batched.realization['dynamic_epoch_drains'] < original.realization['dynamic_epoch_drains']


def test_separate_initializer_law_refuses_the_batched_program(batching):
    from merlin.compile.scheduling.dense_panel_pipeline import DensePanelPipelineResult
    batched, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide')
    owner = batched
    while type(owner) is not DensePanelPipelineResult:
        owner = getattr(owner, 'checked', None) or owner.original
    selected = owner.admission
    assert selected.initialization_configuration == 'ordered_snapshot_before_disjoint_accumulator_issue'
    separate = replace(selected, max_issued_initializations=1,
                       initialization_configuration='separate_drained_initialization')
    from backend.dense_traffic_family import _problem_storage
    p, r, s = _problem_storage(200, 64, 100, True, 'wide')
    from merlin.transforms.dense_planning import dense_blocks
    tiles = batched.realization['panel_geometry']['selected_block_tiles']
    block = next(b for b in dense_blocks(p, r, k_limit=lambda bm, bn: s.k_limit(p, r, bm, bn))
                 if [b.m, b.k, b.n] == tiles)
    from backend.dense import _adapter
    from merlin.compile.scheduling.compact_dense import DenseBiasSource
    a, bias = _adapter(), DenseBiasSource(100, 'i32')
    verify_dense_retained_reduction(owner.kernel, p, block, r, s, a, selected, static_budget=128,
                                    timeout_ms=30000, bias_source=bias)
    with pytest.raises(ValueError, match='initializer exceeds'):
        verify_dense_retained_reduction(owner.kernel, p, block, r, s, a, separate, static_budget=128,
                                        timeout_ms=30000, bias_source=bias)
    # The shared epoch engine (ready readout/wide loads) applies the same bound.
    _verify_dense_epochs(owner.kernel, p, r, s, a, selected, static_budget=128, timeout_ms=30000,
                         bias_source=bias, ordered_accumulator_commits=True, source_phase_fission=True)
    with pytest.raises(ValueError, match='initialization or readout exceeds'):
        _verify_dense_epochs(owner.kernel, p, r, s, a, separate, static_budget=128, timeout_ms=30000,
                             bias_source=bias, ordered_accumulator_commits=True, source_phase_fission=True)
    assert type(selected) is DenseRetainedReductionAdmission


def test_fence_is_dropped_only_for_drained_pure_initializer_epochs(batching):
    batched, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide')
    assert _initializers_drained(batched.kernel)
    # The compact incumbent has no drains: every bias move-in keeps its fence.
    assert not _initializers_drained(_schedule(40, 40, 40, True).kernel)
    # An initializer sharing an epoch with a load is not a pure initializer epoch.
    first = next(c for c, _ in instances(batched.kernel) if c.instr == 'gemmini_bias_mvin')
    load = next(c for c, _ in instances(batched.kernel) if c.instr.startswith('gemmini_mvin_'))
    mixed = replace(batched.kernel, body=(Loop('e', 1, (first, load, Call(DRAIN, ()))),))
    assert not _initializers_drained(mixed)
    assert not _initializers_drained(replace(batched.kernel, body=(Loop('e', 1, (load, Call(DRAIN, ()))),)))


def _context(m, k, n):
    cb = dict(abi_version='0.1', target='gemmini', tensors=dict(
        A=dict(shape=[m, k], dtype='i8', role='input'), W=dict(shape=[k, n], dtype='i8', role='weight'),
        B=dict(shape=[n], dtype='i32', role='bias'), Y=dict(shape=[m, n], dtype='i32', role='output')),
        kernel_abi=dict(kind='whole_program', args=[dict(tensor=t, access='read') for t in 'AWB']
                        + [dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb)


def test_lowering_records_the_omitted_fence_and_emits_a_valid_program(batching):
    ctx = _context(200, 64, 100)
    receipt = lower_dense(ctx, 'A', 'W', 'Y', m=200, k=64, n=100,
                          attributes=dict(bias='B', output_dtype='i32', dense_pipeline='retained'))
    ctx.finish()
    assert receipt['initializer_batch']['applied']
    assert receipt['initializer_fence'].startswith('omitted')
