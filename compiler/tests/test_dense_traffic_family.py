"""K-streamed dense family and its opt-in requested-traffic selection (F3)."""

from dataclasses import replace

import pytest

from backend import isa
from backend.dense import _adapter
from backend.dense_traffic_family import (
    check_streamed_candidate, requested_load_bytes, select_requested_traffic,
    streamed_block, streamed_owner, streamed_schedule, traffic_family_selection,
)
from merlin.compile.scheduling.compact_dense import DenseBiasSource
from merlin.compile.scheduling.dense_panel_pipeline import (
    DensePanelOverlapAdmission, DenseRetainedReductionAdmission,
)
from merlin.compile.scheduling.dense_ready_readout import schedule_dense_pipeline
from merlin.compile.scheduling.dense_segmented_pipeline import (
    DenseSegmentedAdmission, STREAMED_KIND, _assignment, build_dense_segmented_pipeline,
    dense_streamed_blocks, verify_dense_segmented_pipeline,
)
from merlin.compile.scheduling.schedule_ir import make_dense_schedule_plan
from merlin.sched.ir import evaluate, instances


def test_default_selection_keeps_current_behaviour():
    assert traffic_family_selection() == 'off'


def _law(adapter, block):
    pairs, loads = block.m * block.k * block.n, (block.m + block.n) * block.k
    reduction = DenseRetainedReductionAdmission(adapter.configuration_identity,
        adapter.numerical_policy_identity, 'test-ordered', pairs, loads, 2, 8)
    overlap = DensePanelOverlapAdmission(adapter.configuration_identity,
        adapter.numerical_policy_identity, 'test-disjoint', pairs, loads, 2, 8)
    return DenseSegmentedAdmission(overlap, reduction, 'test-combined')


def _small(m, k, n, bias, lhs_rows=256, rhs_rows=256):
    """A deliberately small assigned window so K must stream in segments."""
    from merlin.compile.scheduling.compact_dense import DenseLoopStorage, DenseMemoryView
    from merlin.transforms.dense_planning import DenseProblem, DenseResources
    dim = isa.DIM
    p = DenseProblem(m, k, n, dim, dim, dim, 1, 1, 4, bias=bias)
    s = DenseLoopStorage(DenseMemoryView('lhs', 'spad', dim, 0, lhs_rows),
                         DenseMemoryView('rhs', 'spad', dim, lhs_rows, rhs_rows),
                         DenseMemoryView('acc', 'acc', 4 * dim, 0, 256))
    r = DenseResources(isa.SPAD_ROWS * dim, 256 * 4 * dim, max_m_blocks=4, max_n_blocks=4,
                       max_k_blocks=p.tiles[1], partial_output_tiles=True, partial_output_blocks=True)
    return p, r, s


@pytest.mark.parametrize('shape,bias', [((40, 300, 70), False), ((40, 300, 70), True),
                                        ((16, 512, 16), False), ((33, 257, 49), True)])
def test_streamed_segments_are_source_checked_and_request_each_tile_once_per_output_group(shape, bias):
    a = _adapter()
    p, r, s = _small(*shape, bias)
    blocks = dense_streamed_blocks(p, r, s)
    assert blocks and all(b.k < p.tiles[1] for b in blocks)
    block = min(blocks, key=lambda b: (b.requested_operand_bytes, -b.k))
    r = replace(r, max_k_blocks=block.k)
    lhs, rhs = _assignment(p, block, r, s, streamed=True)
    assert len(lhs) == len(rhs) == 2
    bias_source = DenseBiasSource(p.n, 'i32') if bias else None
    plan = make_dense_schedule_plan(p, r, s, a, source_identity='a' * 64, dtypes=('i8', 'i8', 'i32'),
        static_budget=128, block_tiles=(block.m, block.k, block.n), pipeline_kind=STREAMED_KIND,
        pipeline_prefetch=True, pipeline_issue_order='compute_then_prefetch', bias_source=bias_source)
    result = schedule_dense_pipeline(p, r, s, a, name='streamed', dtypes=('i8', 'i8', 'i32'),
        source_identity='a' * 64, external_buffers_disjoint=True, schedule_plan=plan,
        pipeline_admission=_law(a, block), bias_source=bias_source, readout_mode='separate',
        static_budget=128, timeout_ms=60000)
    assert result.streamed and result.realization['retained_operand'] == 'none'
    assert result.realization['source']['requested_load_bytes'] == (
        block.requested_operand_bytes + result.realization['source']['requested_bias_load_bytes'])
    assert result.realization['overlapped_compute_pairs'] > 0
    # Every actual LHS load lands in one of the two owned LHS slots.
    slots = [(v.base, v.base + v.capacity) for v in lhs]
    for call, env in instances(result.kernel):
        if call.instr == 'gemmini_mvin_lhs':
            row = evaluate(dict(call.args)['addr'], env)
            assert any(lo <= row < hi for lo, hi in slots)
    # The retained-LHS geometry check refuses the streamed program.
    with pytest.raises(ValueError):
        verify_dense_segmented_pipeline(result.kernel, p, block, r, s, a, _law(a, block),
                                        static_budget=128, timeout_ms=60000, bias_source=bias_source)
    # A relabelled kind no longer revalidates.
    with pytest.raises(ValueError, match='geometry kind'):
        replace(result, pipeline_kind='retained_lhs_segmented_k').revalidate()


def test_streamed_slots_refuse_aliasing_and_unsupported_issue_orders():
    a = _adapter()
    p, r, s = _small(40, 300, 70, False)
    block = dense_streamed_blocks(p, r, s)[0]
    r = replace(r, max_k_blocks=block.k)
    with pytest.raises(ValueError, match='alias'):
        _assignment(p, block, r, s, ((0, 0), (0, block.k * block.n * 16)), streamed=True)
    with pytest.raises(ValueError, match='compute-then-prefetch'):
        build_dense_segmented_pipeline(p, block, r, s, a, name='x', dtypes=('i8', 'i8', 'i32'),
                                       issue_order='prefetch_rhs_between_columns', streamed=True)


def test_streamed_epoch_checker_refuses_a_load_into_the_live_slot(monkeypatch):
    import merlin.compile.scheduling.dense_segmented_pipeline as owner
    a = _adapter()
    p, r, s = _small(40, 300, 70, False)
    block = min(dense_streamed_blocks(p, r, s), key=lambda b: (b.requested_operand_bytes, -b.k))
    r = replace(r, max_k_blocks=block.k)
    kernel = build_dense_segmented_pipeline(p, block, r, s, a, name='x', dtypes=('i8', 'i8', 'i32'),
                                            streamed=True)
    verify_dense_segmented_pipeline(kernel, p, block, r, s, a, _law(a, block), static_budget=128,
                                    timeout_ms=60000, streamed=True)
    real = owner._streamed_assignment

    def one_lhs_slot(problem, block, resources, storage, window_offsets=None):
        # Construction only: both LHS segments share one window, so a future
        # LHS segment overwrites the rows the current epoch's computes read.
        lhs, rhs = real(problem, block, resources, storage, window_offsets)
        return (lhs[0], lhs[0]), rhs

    monkeypatch.setattr(owner, '_streamed_assignment', one_lhs_slot)
    broken = build_dense_segmented_pipeline(p, block, r, s, a, name='x', dtypes=('i8', 'i8', 'i32'),
                                            streamed=True)
    monkeypatch.undo()
    with pytest.raises(ValueError, match='overlapping in-flight'):
        verify_dense_segmented_pipeline(broken, p, block, r, s, a, _law(a, block), static_budget=128,
                                        timeout_ms=60000, streamed=True)


def test_large_k_block_comes_from_capacity_and_panel_geometry():
    block, p, _, _ = streamed_block(128, 5632, 2048, False, 'wide', isa.ACC_ROWS)
    # Full M (8 tiles), 8 N tiles: the complete 1024-row accumulator; two
    # LHS and two RHS 32-tile segments fill the two 8192-row operand views.
    assert (block.m, block.k, block.n) == (8, 32, 8)
    assert block.requested_operand_bytes == 128 * 5632 * 16 + 5632 * 2048
    half, _, _, _ = streamed_block(128, 5632, 2048, False, 'wide', isa.ACC_ROWS // 2)
    assert half.m * half.n * 16 <= isa.ACC_ROWS // 2
    assert half.requested_operand_bytes > block.requested_operand_bytes
    # One K segment is not streaming.
    assert streamed_block(128, 64, 128, False, 'wide', isa.ACC_ROWS)[0] is None


def test_streaming_candidate_wins_only_on_fewer_measured_bytes(monkeypatch):
    from backend.dense_pipeline import retained_schedule
    from backend.dense_pipeline_policy import DensePipelineCandidates, DensePipelineSource
    m, k, n = 128, 2048, 256
    retained, rr = retained_schedule(m, k, n, False, False, geometry='wide')
    segmented, sr = retained_schedule(m, k, n, False, False, True, geometry='wide')
    source = DensePipelineSource(m, k, n, False, False, 'wide', 'half')
    candidates = DensePipelineCandidates(source, retained, rr, segmented, sr, tuple(
        (name, None if v is None else v.kernel.digest()) for name, v in
        (('retained', retained), ('segmented', segmented))))
    schedule, refusal, extended, receipt = select_requested_traffic(source, candidates, 'segmented', mode='on')
    assert refusal is None and receipt['selected'] == 'streaming' and schedule is extended.streaming
    assert streamed_owner(schedule) is not None
    measured = receipt['measured_requested_load_bytes']
    assert measured['streaming'] < measured['segmented'] == requested_load_bytes(segmented)
    assert check_streamed_candidate(schedule, source) == [8, 32, 8]
    # Both streamed operands use checked 4-tile block move-ins (K runs for LHS).
    changes = schedule.realization['segmented_block_transfers']['proposal']['changes']
    assert {c['original_trips'] for c in changes} == {32, 8}
    assert all(c['tiles_per_command'] == 4 for c in changes)
    extended.revalidate()
    # A retained-LHS segmented artifact cannot pose as the streamed candidate.
    forged = replace(extended, streaming=segmented, kernel_identities=(
        *candidates.kernel_identities, ('streaming', segmented.kernel.digest())))
    with pytest.raises(ValueError):
        forged.revalidate()
    # A cheaper incumbent keeps its family; the streamed block is not even built.
    small = DensePipelineSource(128, 128, 64, False, False, 'wide', 'half')
    r2, rr2 = retained_schedule(128, 128, 64, False, False, geometry='wide')
    c2 = DensePipelineCandidates(small, r2, rr2, None, 'not legal', (('retained', r2.kernel.digest()),
                                                                     ('segmented', None)))
    kept, _, ext2, rec2 = select_requested_traffic(small, c2, 'retained', mode='on')
    assert kept is r2 and rec2['selected'] == 'retained' and ext2.streaming is None
    assert ext2.streaming_refusal


def test_streamed_schedule_bias_and_readout_headroom():
    result, refusal = streamed_schedule(64, 1100, 48, True, 'wide', isa.ACC_ROWS // 2, 'block64')
    assert refusal is None
    bounds = result.realization['streamed_epoch_bounds']
    assert bounds['accumulator_rows'] <= bounds['accumulator_row_cap'] == isa.ACC_ROWS // 2
    assert result.realization['source']['bias_initializations'] > 0
    result.revalidate()
