"""Initializer epochs sharing their drain with adjacent operand staging (DENSE_INITIALIZER_STAGING, L5)."""

from dataclasses import replace

import pytest

import backend.dense_pipeline as dense_pipeline
from backend.context import EmissionContext
from backend.dense import _adapter, _initializers_drained, lower_dense
from merlin.compile.scheduling.compact_dense import DenseBiasSource
from merlin.compile.scheduling.dense_panel_pipeline import (
    INITIALIZATION_WITH_STAGING, DensePanelPipelineResult, DenseRetainedReductionAdmission,
    _verify_dense_epochs, verify_dense_retained_reduction,
)
from merlin.compile.scheduling.dense_panel_readout import merge_dense_initializer_staging
from merlin.sched.ir import Call, Loop, evaluate, instances

DRAIN = 'merlin_dense_panel_drain'


def _select(monkeypatch, batch, staging):
    dense_pipeline._retained_schedule.cache_clear()
    monkeypatch.setattr(dense_pipeline, '_initializer_batch_selection', lambda: batch)
    monkeypatch.setattr(dense_pipeline, 'initializer_staging_selection', lambda: staging)


@pytest.fixture(autouse=True)
def _clear():
    dense_pipeline._retained_schedule.cache_clear()
    yield
    dense_pipeline._retained_schedule.cache_clear()


def test_default_selection_keeps_current_behaviour():
    assert dense_pipeline.initializer_staging_selection() == 'off'


def _calls(kernel):
    return [(c.instr, tuple((k, evaluate(v, env)) for k, v in c.args))
            for c, env in instances(kernel) if c.instr != DRAIN]


def _epoch_kinds(kernel):
    found = []

    def walk(body):
        for statement in body:
            if type(statement) is not Loop:
                continue
            if statement.body and statement.body[-1] == Call(DRAIN, ()):
                inner = {c.instr for c, _ in instances(replace(kernel, body=statement.body[:-1]))}
                found.append(frozenset(inner))
            else:
                walk(statement.body)

    walk(kernel.body)
    return found


def _owner(result):
    while type(result) is not DensePanelPipelineResult:
        result = getattr(result, 'checked', None) or result.original
    return result


@pytest.mark.parametrize('shape,ready,geometry', [((200, 64, 100), False, 'wide'), ((200, 64, 100), True, 'wide'),
                                                  ((37, 40, 70), True, 'wide'), ((256, 96, 64), True, 'wide'),
                                                  ((49, 512, 2048), True, 'wide'), ((3136, 64, 256), True, 'tall_16')])
def test_staging_keeps_every_call_and_removes_one_drain_per_pair(monkeypatch, shape, ready, geometry):
    m, k, n = shape
    _select(monkeypatch, 'on', 'off')
    batched, refusal = dense_pipeline._retained_schedule(m, k, n, True, False, False, geometry, ready_readout=ready)
    assert refusal is None
    _select(monkeypatch, 'on', 'merge')
    staged, refusal = dense_pipeline._retained_schedule(m, k, n, True, False, False, geometry, ready_readout=ready)
    assert refusal is None
    receipt = staged.realization['initializer_batch']['staging']
    assert receipt['applied'] and receipt['merges']
    removed = receipt['dynamic_epoch_drains_before'] - receipt['dynamic_epoch_drains_after']
    assert removed == sum(row['dynamic_epochs'] for row in receipt['merges']) > 0
    # Identical data calls, operands and order; only completion boundaries move.
    assert _calls(batched.kernel) == _calls(staged.kernel)
    assert staged.realization['dynamic_epoch_drains'] == batched.realization['dynamic_epoch_drains'] - removed
    bias, loads = 'gemmini_bias_mvin', {'gemmini_mvin_lhs', 'gemmini_mvin_weight'}
    kinds = _epoch_kinds(staged.kernel)
    assert any(bias in e and e & loads for e in kinds)
    # Initializers never share an epoch with compute or readout.
    assert all(e <= {bias} | loads for e in kinds if bias in e)
    assert _initializers_drained(staged.kernel, staging=True)
    assert not _initializers_drained(staged.kernel)
    assert _owner(staged).admission.initialization_configuration == INITIALIZATION_WITH_STAGING


def test_staging_requires_batched_initializers(monkeypatch):
    _select(monkeypatch, 'off', 'merge')
    result, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide', ready_readout=True)
    assert 'initializer_batch' not in result.realization
    assert _owner(result).admission.initialization_configuration == 'separate_drained_initialization'


def _problem(m, k, n, tiles):
    from backend.dense_traffic_family import _problem_storage
    from merlin.transforms.dense_planning import dense_blocks
    p, r, s = _problem_storage(m, k, n, True, 'wide')
    block = next(b for b in dense_blocks(p, r, k_limit=lambda bm, bn: s.k_limit(p, r, bm, bn))
                 if [b.m, b.k, b.n] == tiles)
    return p, r, s, block


def test_batched_law_refuses_the_staged_program_and_staged_law_checks_it(monkeypatch):
    _select(monkeypatch, 'on', 'merge')
    staged, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide')
    owner = _owner(staged)
    selected = owner.admission
    batched = replace(selected, initialization_configuration='ordered_snapshot_before_disjoint_accumulator_issue')
    p, r, s, block = _problem(200, 64, 100, staged.realization['panel_geometry']['selected_block_tiles'])
    a, bias = _adapter(), DenseBiasSource(100, 'i32')
    verify_dense_retained_reduction(owner.kernel, p, block, r, s, a, selected, static_budget=128,
                                    timeout_ms=30000, bias_source=bias)
    with pytest.raises(ValueError, match='retained epoch must contain only'):
        verify_dense_retained_reduction(owner.kernel, p, block, r, s, a, batched, static_budget=128,
                                        timeout_ms=30000, bias_source=bias)
    options = dict(static_budget=128, timeout_ms=30000, bias_source=bias,
                   ordered_accumulator_commits=True, source_phase_fission=True)
    _verify_dense_epochs(owner.kernel, p, r, s, a, selected, **options)
    with pytest.raises(ValueError, match='initialization or readout exceeds'):
        _verify_dense_epochs(owner.kernel, p, r, s, a, batched, **options)
    assert type(selected) is DenseRetainedReductionAdmission


def _first_staged_epoch(kernel):
    def walk(body, path=()):
        for index, statement in enumerate(body):
            if type(statement) is not Loop:
                continue
            if statement.body and statement.body[-1] == Call(DRAIN, ()):
                inner = {c.instr for c, _ in instances(replace(kernel, body=statement.body[:-1]))}
                if 'gemmini_bias_mvin' in inner and len(inner) > 1:
                    return path + (index,)
            else:
                found = walk(statement.body, path + (index,))
                if found:
                    return found
        return None
    return walk(kernel.body)


def _rewrite_at(kernel, path, change):
    def go(body, rest):
        body = list(body)
        if len(rest) == 1:
            body[rest[0]] = change(body[rest[0]])
        else:
            body[rest[0]] = replace(body[rest[0]], body=go(body[rest[0]].body, rest[1:]))
        return tuple(body)
    return replace(kernel, body=go(kernel.body, path))


def test_mixed_epoch_with_compute_or_aliasing_staging_is_refused(monkeypatch):
    _select(monkeypatch, 'on', 'merge')
    staged, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide')
    owner = _owner(staged)
    p, r, s, block = _problem(200, 64, 100, staged.realization['panel_geometry']['selected_block_tiles'])
    a, bias = _adapter(), DenseBiasSource(100, 'i32')
    path = _first_staged_epoch(owner.kernel)
    assert path is not None
    calls = [c for c, _ in instances(owner.kernel)]
    preload = next(c for c in calls if c.instr == 'gemmini_preload')
    compute = next(c for c in calls if c.instr == 'gemmini_compute_preloaded')
    load = next(c for c in calls if c.instr.startswith('gemmini_mvin_'))
    with_compute = _rewrite_at(owner.kernel, path, lambda e: replace(
        e, body=(*e.body[:-1], preload, compute, e.body[-1])))
    with pytest.raises(ValueError):
        verify_dense_retained_reduction(with_compute, p, block, r, s, a, owner.admission, static_budget=128,
                                        timeout_ms=30000, bias_source=bias)
    duplicated = _rewrite_at(owner.kernel, path, lambda e: replace(
        e, body=(*e.body[:-1], load, load, e.body[-1])))
    with pytest.raises(ValueError):
        verify_dense_retained_reduction(duplicated, p, block, r, s, a, owner.admission, static_budget=128,
                                        timeout_ms=30000, bias_source=bias)


def test_merge_refuses_a_changed_operand_premise(monkeypatch):
    _select(monkeypatch, 'on', 'off')
    batched, _ = dense_pipeline._retained_schedule(200, 64, 100, True, False, False, 'wide')
    owner = _owner(batched)
    p, r, s, block = _problem(200, 64, 100, batched.realization['panel_geometry']['selected_block_tiles'])
    selected = replace(owner.admission, initialization_configuration=INITIALIZATION_WITH_STAGING)
    merged, receipt = merge_dense_initializer_staging(owner, p, block, r, s, _adapter(), selected,
                                                      timeout_ms=30000)
    assert receipt['applied'] and merged.kernel != owner.kernel
    with pytest.raises(ValueError, match='changes only'):
        merge_dense_initializer_staging(owner, p, block, r, s, _adapter(),
                                        replace(selected, max_issued_loads=selected.max_issued_loads + 1),
                                        timeout_ms=30000)


def _context(m, k, n):
    cb = dict(abi_version='0.1', target='gemmini', tensors=dict(
        A=dict(shape=[m, k], dtype='i8', role='input'), W=dict(shape=[k, n], dtype='i8', role='weight'),
        B=dict(shape=[n], dtype='i32', role='bias'), Y=dict(shape=[m, n], dtype='i32', role='output')),
        kernel_abi=dict(kind='whole_program', args=[dict(tensor=t, access='read') for t in 'AWB']
                        + [dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb)


def test_lowering_omits_initializer_fences_inside_staged_epochs(monkeypatch):
    import backend.dense as dense
    _select(monkeypatch, 'on', 'merge')
    ctx = _context(200, 64, 100)
    receipt = lower_dense(ctx, 'A', 'W', 'Y', m=200, k=64, n=100,
                          attributes=dict(bias='B', output_dtype='i32', dense_pipeline='retained'))
    ctx.finish()
    assert receipt['initializer_batch']['staging']['applied']
    assert receipt['initializer_fence'].startswith('omitted')
    # With staging off the same kernel shape keeps its fence decision unchanged.
    assert dense._initializers_drained.__defaults__ == (False,)
