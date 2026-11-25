"""Opt-in dense family choice by requested operand traffic over checked artifacts.

Three families can implement one uniform-column dense source:

* retained full-K (``retained``): complete LHS and RHS K panels per output block;
* retained-LHS segmented K (``segmented``): complete LHS panel, two RHS K slots;
* K-streamed segments (``streaming``): two disjoint (LHS segment, RHS segment)
  slot pairs, so M is bounded by the accumulator, never by the full-K LHS.

The streamed candidate is built by the shared segmented constructor under the
same combined ordered-commit/disjoint-future-load law and checked by the same
source/epoch verifier. Its block bounds come from the selected panel geometry
and physical capacity, never from a shape. Selection compares the requested
load bytes MEASURED from each candidate's checked program; ties keep the
existing family preference. Bytes are a construction criterion, not a cycle
estimate: no timing, profiling or target execution is claimed here.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from merlin.compile.tuning_knobs import knob

from . import isa

VALUES = ('off', 'on', 'on_all_families', 'on_readout_headroom')
ROOT = Path(__file__).resolve().parents[1]


def traffic_family_selection():
    """``on``: the streamed candidate challenges the capacity-stage family.

    ``on_all_families`` additionally re-ranks retained against segmented by the
    same measured bytes; ``on_readout_headroom`` is ``on`` with the streamed
    accumulator footprint capped at half of the private accumulator.
    """
    return knob('DENSE_TRAFFIC_FAMILY', default='off', values=VALUES, root=ROOT)


def accumulator_row_cap(mode):
    """Accumulator rows the streamed candidate may own.

    ``on``/``on_all_families`` admit the complete private accumulator.
    ``on_readout_headroom`` keeps half of it free. This family (like the
    retained-LHS segmented one) reuses one ACC region per output group and
    drains before reuse, so headroom alone grants no readout/compute overlap.
    """
    if mode in ('on', 'on_all_families'):
        return isa.ACC_ROWS
    if mode == 'on_readout_headroom':
        return isa.ACC_ROWS // 2
    raise ValueError('requested-traffic family is not selected')


def _setting(name, default, values):
    return knob(name, default=default, values=values, root=ROOT)


def _problem_storage(m, k, n, bias, geometry):
    from merlin.compile.scheduling.compact_dense import DenseLoopStorage, DenseMemoryView
    from merlin.transforms.dense_planning import DenseProblem, DenseResources
    from .dense_pipeline import PANEL_GEOMETRIES
    dim = isa.DIM
    p = DenseProblem(m, k, n, dim, dim, dim, 1, 1, 4, bias=bias)
    # The identical assigned views of the retained/segmented families.
    s = DenseLoopStorage(DenseMemoryView('lhs', 'spad', dim, 0, isa.SPAD_ROWS//2),
        DenseMemoryView('rhs', 'spad', dim, isa.SPAD_ROWS//2, isa.SPAD_ROWS//2),
        DenseMemoryView('acc', 'acc', 4*dim, 0, isa.ACC_ROWS))
    max_m, max_n = PANEL_GEOMETRIES[geometry]
    r = DenseResources(isa.SPAD_ROWS*dim, isa.ACC_ROWS*4*dim, max_m_blocks=max_m,
        max_n_blocks=max_n, max_k_blocks=p.tiles[1], partial_output_tiles=True,
        partial_output_blocks=True)
    return p, r, s


def streamed_block(m, k, n, bias, geometry, acc_rows):
    """Capacity-legal streamed block with least requested operand bytes, or None.

    Every block keeps two LHS and two RHS K-segment slots inside the original
    assigned views and at most ``acc_rows`` accumulator rows. At least two K
    segments are required: one segment has nothing to stream.
    """
    from merlin.compile.scheduling.dense_segmented_pipeline import dense_streamed_blocks
    p, r, s = _problem_storage(m, k, n, bias, geometry)
    if p.tiles[1] < 2:
        return None, p, r, s
    choices = [b for b in dense_streamed_blocks(p, r, s)
               if b.k < p.tiles[1] and b.m * b.n * p.tile_m <= acc_rows]
    if not choices:
        return None, p, r, s
    block = min(choices, key=lambda b: (b.requested_operand_bytes, -b.k, b.loads,
                                        -b.m * b.n, b.m, b.n))
    return block, p, r, s


@lru_cache(maxsize=64)
def streamed_schedule(m, k, n, bias, geometry, acc_rows, segmented_transfers='primitive'):
    """Return ``(checked streamed result, refusal)`` through the shared consumer."""
    from dataclasses import replace
    from merlin.compile.scheduling.compact_dense import DenseBiasSource
    from merlin.compile.scheduling.dense_panel_pipeline import (
        DensePanelOverlapAdmission, DenseRetainedReductionAdmission)
    from merlin.compile.scheduling.dense_segmented_pipeline import (
        DenseSegmentedAdmission, STREAMED_KIND)
    from merlin.compile.scheduling.dense_ready_readout import schedule_dense_pipeline
    from merlin.compile.scheduling.schedule_ir import make_dense_schedule_plan
    from .dense import _adapter
    from .dense_pipeline import SEGMENTED_VERIFICATION_TIMEOUT_MS, _record_geometry
    block, p, r, s = streamed_block(m, k, n, bias, geometry, acc_rows)
    if block is None:
        return None, 'no capacity-legal K-streamed block with at least two K segments'
    # Like the segmented family, bind the selected segment as the K resource
    # bound of every consumer (plan, schedule, verifier and panel facts).
    r = replace(r, max_k_blocks=block.k)
    a = _adapter()
    evidence = json.loads(Path(__file__).with_name('dense_ordering.json').read_text())
    if evidence['completion_order']['execute']['order'] != 'in_order':
        return None, 'selected execute completion order is unknown'
    # Finite issued budgets of one epoch: current pairs, future LHS+RHS loads.
    pairs = max(1, block.m * block.k * block.n)
    loads = max(1, (block.m + block.n) * block.k)
    reduction = DenseRetainedReductionAdmission(a.configuration_identity, a.numerical_policy_identity,
        evidence['identity'], pairs, loads, 2, 8)
    overlap = DensePanelOverlapAdmission(a.configuration_identity, a.numerical_policy_identity,
        evidence['identity'] + ':disjoint-owned-operand-windows', pairs, loads, 2, 8)
    law = DenseSegmentedAdmission(overlap, reduction,
        evidence['identity'] + ':pure-inorder-execute-with-disjoint-future-operand-loads')
    bias_source = DenseBiasSource(n, 'i32') if bias else None
    source = sha256(json.dumps([m, k, n, bias, 'i8-i8-i32'], sort_keys=True).encode()).hexdigest()
    plan = make_dense_schedule_plan(p, r, s, a, source_identity=source, dtypes=('i8', 'i8', 'i32'),
        static_budget=128, block_tiles=(block.m, block.k, block.n), pipeline_kind=STREAMED_KIND,
        pipeline_prefetch=True, pipeline_issue_order='compute_then_prefetch', bias_source=bias_source)
    result = schedule_dense_pipeline(p, r, s, a, name='dense_streamed', dtypes=('i8', 'i8', 'i32'),
        source_identity=source, external_buffers_disjoint=True, schedule_plan=plan,
        pipeline_admission=law, bias_source=bias_source, readout_mode='separate',
        static_budget=128, timeout_ms=SEGMENTED_VERIFICATION_TIMEOUT_MS)
    _record_geometry(result, geometry, block, p, r, s)
    result.realization['verification_timeout_ms'] = SEGMENTED_VERIFICATION_TIMEOUT_MS
    result.realization['streamed_epoch_bounds'] = {
        'lhs_slot_rows': block.m * block.k * isa.DIM, 'rhs_slot_rows': block.k * block.n * isa.DIM,
        'lhs_slots': 2, 'rhs_slots': 2, 'segment_k_tiles': block.k,
        'original_k_tiles': p.tiles[1],
        'accumulator_rows': block.m * block.n * isa.DIM, 'accumulator_row_cap': acc_rows,
        'assigned_lhs_rows': s.lhs.capacity, 'assigned_rhs_rows': s.rhs.capacity,
        'max_issued_loads': loads, 'max_issued_compute_pairs': pairs,
        'pending_loads': 8, 'pending_compute_pairs': 2,
        'analytic_requested_operand_bytes': block.requested_operand_bytes}
    if segmented_transfers == 'block64':
        # Both streamed operands use the selected block move-in law: each slot
        # lays adjacent K tiles of an LHS row block in consecutive DIM rows.
        from .dense_segmented_transfers import select_segmented_block_transfers
        result, receipt = select_segmented_block_transfers(result, p, block, r, s, a,
                                                           roles=('weight', 'lhs'))
        result.realization['segmented_block_transfers'] = receipt
    result.revalidate()
    return result, None


def streamed_owner(result):
    """The checked streamed segmented owner beneath selected transfer refinements."""
    from merlin.compile.scheduling.dense_segmented_pipeline import DenseSegmentedPipelineResult
    from merlin.compile.scheduling.panel_tile_loads import PanelTileLoadResult
    from .dense_rhs_transfers import DenseRhsTransferResult
    owner = result
    if type(owner) is DenseRhsTransferResult:
        owner = owner.checked
        if type(owner) is PanelTileLoadResult:
            owner = owner.original
    if type(owner) is not DenseSegmentedPipelineResult or not owner.streamed:
        return None
    return owner


def check_streamed_candidate(result, source):
    """Facts of an actual streamed candidate; refuse anything else."""
    owner = streamed_owner(result)
    if owner is None:
        raise ValueError('streaming candidate must be an actual checked streamed segmented owner')
    owner.revalidate()
    kt = (source.k + isa.DIM - 1) // isa.DIM
    block = result.realization['panel_geometry']['selected_block_tiles']
    bounds = result.realization['streamed_epoch_bounds']
    if (owner.realization['schedule_ir']['pipeline_kind'] != 'streamed_segmented_k'
            or block[1] >= kt or bounds['lhs_slots'] != 2 or bounds['rhs_slots'] != 2
            or bounds['lhs_slot_rows'] != block[0] * block[1] * isa.DIM
            or bounds['rhs_slot_rows'] != block[1] * block[2] * isa.DIM
            or bounds['segment_k_tiles'] != block[1] or bounds['original_k_tiles'] != kt
            or bounds['accumulator_rows'] != block[0] * block[2] * isa.DIM
            or bounds['accumulator_rows'] > bounds['accumulator_row_cap']
            or 2 * bounds['lhs_slot_rows'] > bounds['assigned_lhs_rows']
            or 2 * bounds['rhs_slot_rows'] > bounds['assigned_rhs_rows']):
        raise ValueError('streaming policy needs the actual two-slot LHS/RHS segment realization')
    return block


def requested_load_bytes(result):
    """Measured requested load bytes of the checked source realization."""
    source = result.realization.get('source')
    if type(source) is not dict or type(source.get('requested_load_bytes')) is not int:
        raise ValueError('dense family candidate has no checked requested-load realization')
    return source['requested_load_bytes']


def _operand_bytes(result):
    source = result.realization['source']
    return source['requested_lhs_bytes'] + source['requested_rhs_bytes']


def select_requested_traffic(source, candidates, incumbent, *, mode):
    """Extend actual retained/segmented candidates with streaming; select by bytes.

    ``candidates`` is the checked DensePipelineCandidates of the capacity stage
    and ``incumbent`` the name its predicate policy selected. Returns the actual
    selected artifact, its refusal, the extended candidates and a receipt.
    """
    from dataclasses import replace
    from merlin.compile.scheduling.compact_verification import DenseVerificationUnavailable
    from merlin.transforms.pipeline_policy import (
        PipelinePolicy, PipelineVariant, PolicyFacts, ResourcePredicate, execute_policy)
    from merlin.transforms.pipeline_state import PipelineContext
    from .dense_pipeline_policy import (OUTPUT, pipeline_policy_facts, pipeline_policy_registry,
        pipeline_policy_session)
    candidates.revalidate()
    if incumbent not in ('retained', 'segmented'):
        raise ValueError('requested-traffic stage needs the actual capacity-stage selection')
    acc_rows = accumulator_row_cap(mode)
    # Families ranked by bytes: the capacity-stage choice (and, explicitly,
    # the other full-LHS family) plus the K-streamed challenger.
    ranked = ('retained', 'segmented') if mode == 'on_all_families' else (incumbent,)
    legal = {name: getattr(candidates, name) for name in ranked
             if getattr(candidates, name) is not None}
    if not legal:
        raise ValueError('requested-traffic stage needs the actual selected incumbent artifact')
    floor = min(_operand_bytes(r) for r in legal.values())
    block, _, _, _ = streamed_block(source.m, source.k, source.n, source.bias, source.geometry, acc_rows)
    streaming, refusal = None, None
    if source.column_scales:
        refusal = 'K-streamed family covers uniform-column readout sources only'
    elif block is None:
        refusal = 'no capacity-legal K-streamed block with at least two K segments'
    elif block.requested_operand_bytes >= floor:
        # The streamed program requests exactly these logical bytes; a candidate
        # that cannot lower traffic is not constructed or verified.
        refusal = ('K-streamed block cannot reduce requested operand bytes: %d >= %d'
                   % (block.requested_operand_bytes, floor))
    else:
        transfers = _setting('DENSE_SEGMENTED_TRANSFERS', 'primitive', ('primitive', 'block64'))
        try:
            streaming, refusal = streamed_schedule(source.m, source.k, source.n, source.bias,
                source.geometry, acc_rows, transfers)
        except DenseVerificationUnavailable as exc:
            streaming, refusal = None, type(exc).__name__ + ': ' + str(exc)
    extended = replace(candidates, streaming=streaming, streaming_refusal=refusal,
        kernel_identities=(*candidates.kernel_identities,
                           ('streaming', None if streaming is None else streaming.kernel.digest())))
    extended.revalidate()
    measured = {name: requested_load_bytes(getattr(extended, name))
                for name in ('retained', 'segmented', 'streaming') if getattr(extended, name) is not None}
    other = 'segmented' if incumbent == 'retained' else 'retained'
    preference = (incumbent, other, 'streaming')
    eligible = [name for name in measured if name in (*ranked, 'streaming')]
    selected = min(eligible, key=lambda name: (measured[name], preference.index(name)))
    context = PipelineContext(resources=sha256(json.dumps({
        'dim': isa.DIM, 'spad_rows': isa.SPAD_ROWS, 'acc_rows': isa.ACC_ROWS,
        'geometry': source.geometry, 'streamed_acc_row_cap': acc_rows,
        'kernels': dict(extended.kernel_identities), 'measured': measured,
    }, sort_keys=True).encode()).hexdigest(),
        execution=sha256(Path(__file__).with_name('dense_ordering.json').read_bytes()).hexdigest())
    session = pipeline_policy_session(source, context=context)
    original = pipeline_policy_facts(session, extended)
    resources = dict(original.resources)
    for name in ('retained', 'segmented', 'streaming'):
        resources[name + '_requested_load_bytes'] = measured.get(name, 0)
        resources['least_traffic_' + name] = int(selected == name)
    facts = PolicyFacts(session.stamp(), shapes=original.shapes, element_types=original.element_types,
        layouts=original.layouts, operations=original.operations,
        resources=tuple(sorted(resources.items())))
    policy = PipelinePolicy((
        PipelineVariant('streaming', ('dense_pipeline_streaming',), (
            ResourcePredicate('streaming_legal', 1), ResourcePredicate('least_traffic_streaming', 1))),
        PipelineVariant('segmented', ('dense_pipeline_segmented',), (
            ResourcePredicate('segmented_legal', 1), ResourcePredicate('least_traffic_segmented', 1))),
        PipelineVariant('retained', ('dense_pipeline_retained',))), fallback='retained')
    executed = execute_policy(session, policy, pipeline_policy_registry(extended), facts, output=OUTPUT)
    schedule, selected_refusal = executed.artifact
    name = next(n for n in ('streaming', 'segmented', 'retained') if getattr(extended, n) is schedule)
    if name != selected:
        raise ValueError('requested-traffic policy executed a different candidate than its facts')
    receipt = {'schema': 'dense_requested_traffic_family.v1', 'selection': mode,
        'selected': name, 'incumbent': incumbent, 'preference': list(preference),
        'ranked_families': [*ranked, 'streaming'],
        'measured_requested_load_bytes': measured,
        'streamed_accumulator_row_cap': acc_rows,
        'streamed_block': None if block is None else [block.m, block.k, block.n],
        'candidate_kernels': dict(extended.kernel_identities),
        'candidate_refusals': {'retained': extended.retained_refusal,
            'segmented': extended.segmented_refusal, 'streaming': extended.streaming_refusal},
        'resources': resources, 'policy': executed.receipt,
        'criterion': 'least measured requested load bytes; ties keep the existing family preference',
        'timing': 'not_established'}
    return schedule, selected_refusal, extended, receipt
