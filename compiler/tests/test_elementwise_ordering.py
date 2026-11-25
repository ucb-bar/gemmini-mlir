"""Tracked elementwise epoch ordering must be checked, exact and opt-in."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend import elementwise_batches as EB
from backend import isa
from backend.elementwise import lower_bias, lower_movement, lower_residual
from merlin.sched.ir import Loop, concretize, instances

from test_elementwise_batches import _context, bias_layout, flat

ROOT = Path(__file__).resolve().parents[1]


def test_knob_is_declared_and_defaults_to_drained_epochs():
    declared = json.loads((ROOT / 'TUNING_KNOBS.json').read_text())['knobs']['ELEMENTWISE_ORDERING']
    assert declared['values'] == ['drained', 'tracked']
    assert json.loads((ROOT / 'tuning.json').read_text())['ELEMENTWISE_ORDERING'] == 'drained'
    assert EB.ordering_selection({}) == 'drained'
    with pytest.raises(EB.ElementwiseBatchError):
        EB.ordering_selection({'elementwise_ordering': 'none'})


def test_tracked_admission_names_both_accumulator_waits_for_every_load_class():
    gate = EB.tracked_admission()
    pairs = {(w['older'], w['younger']) for w in gate['accumulator_waits']}
    for load in EB.TRACKED_LOADS:
        assert (load, EB.TRACKED_STORE) in pairs and (EB.TRACKED_STORE, load) in pairs
    assert all(w['overlap'] == 'completion' and w['tracked'] is True for w in gate['accumulator_waits'])
    assert 'drain retained' in gate['seed_accumulate']


def test_drained_plan_is_unchanged():
    layout = flat(100352, 2)
    default, proof = EB.plan(layout)
    explicit, _ = EB.plan(layout, ordering='drained')
    assert default is explicit
    assert 'ordering' not in proof and EB.TRACK not in default.text()


@pytest.mark.parametrize('count', [5, 256, 512, 100352, 256 * 65 + 37, 300, 16 * 70 + 3, 802816])
@pytest.mark.parametrize('loads', [1, 2])
def test_tracked_proof_keeps_only_seed_to_accumulate_drains(count, loads):
    layout = flat(count, loads)
    kernel, proof = EB.plan(layout, ordering='tracked')
    assert kernel is not None, proof
    assert proof['ordering'] == 'tracked'
    assert proof['output_elements'] == count
    assert proof['max_simultaneous_accumulator_rows'] <= isa.ACC_ROWS
    epochs = proof['dynamic_batch_epochs']
    assert proof['dynamic_completion_drains'] == (loads - 1) * epochs
    assert proof['dynamic_tracked_boundaries'] == 2 * epochs
    drained, drained_proof = EB.plan(layout)
    if drained is not None:
        # Same epochs and slots; only boundary kinds differ.
        assert drained_proof['dynamic_batch_epochs'] == epochs
        assert drained_proof['logical_projection_sha256'] == proof['logical_projection_sha256']


@pytest.mark.parametrize('m,n', [(1024, 64), (37, 2100), (17, 33)])
def test_tracked_bias_epochs(m, n):
    kernel, proof = EB.plan(bias_layout(m, n), 'column_bias', (m, n), ordering='tracked')
    assert kernel is not None, proof
    assert proof['dynamic_completion_drains'] == proof['dynamic_batch_epochs']


def _boundary_map(body, change):
    out = []
    for o in body:
        if isinstance(o, Loop):
            out.append(replace(o, body=_boundary_map(o.body, change)))
        else:
            out.append(change(o))
    return tuple(out)


def test_refuses_tracked_seed_boundary_undeclared_tracking_and_bad_slots():
    layout = flat(100352, 2)
    kernel, _ = EB.plan(layout, ordering='tracked')
    no_seed_drain = replace(kernel, body=_boundary_map(
        kernel.body, lambda o: EB._call(EB.TRACK) if o.instr == EB.DRAIN else o))
    with pytest.raises(EB.ElementwiseBatchError, match='tracked boundary'):
        EB.check_projection(no_seed_drain, layout)
    undeclared = replace(kernel, attrs=(('elementwise_schedule', 'batched'),))
    with pytest.raises(EB.ElementwiseBatchError, match='tracked boundary'):
        EB.check_projection(undeclared, layout)
    # Readout from a different slot than its loads breaks the load -> readout
    # -> later load chain and is refused by the ownership proof.
    shifted = replace(kernel, body=_boundary_map(kernel.body, lambda o: replace(o, args=tuple(
        (k, v + 16 if k == 'row' else v) for k, v in o.args)) if o.instr == EB.STORE else o))
    with pytest.raises(EB.ElementwiseBatchError, match='ownership'):
        EB.check_projection(shifted, layout)


def test_tracked_route_is_refused_without_the_recorded_waits(monkeypatch):
    def missing():
        raise EB.ElementwiseBatchError('tracked elementwise ordering lacks the accumulator overlap wait')
    EB._plan.cache_clear()
    monkeypatch.setattr(EB, 'tracked_admission', missing)
    try:
        kernel, reason = EB.plan(flat(100352 + 16, 2), ordering='tracked')
        assert kernel is None and 'overlap wait' in reason['batch_refusal']
    finally:
        EB._plan.cache_clear()


def _simulate(kernel, layout, memory, names, rng, *, honor_tracking=True):
    """Row-level timed model of the selected hardware rules.

    Loads issue in program order and complete in any order; readouts issue
    after the previous readout completes; a drain waits for everything
    issued; with ``honor_tracking`` a readout waits for every older
    overlapping load and a load for every older overlapping readout (the
    recorded ``tracked`` overlap waits). Every row reads its source and
    writes its destination at independent random instants inside the
    command's interval. Aliasing is real through ``names``.
    """
    acc = np.zeros((isa.ACC_ROWS, isa.DIM), np.int64)
    history, events = [], []
    barrier = last_load_start = last_store_end = 0.0
    for seq, (call, env) in enumerate(instances(kernel)):
        if call.instr == EB.DRAIN:
            barrier = max([barrier] + [h[3] for h in history])
            continue
        if call.instr == EB.TRACK:
            continue
        a = concretize(call, env)
        rows = set(range(a['row'], a['row'] + a['rows']))
        store = call.instr == EB.STORE
        start = max(barrier, last_store_end if store else last_load_start)
        if honor_tracking:
            for kind, other, _, end in history:
                if kind != store and rows & other:
                    start = max(start, end)
        start += rng.uniform(0, 2)
        end = start + rng.uniform(1, 60)
        history.append((store, rows, start, end))
        if store:
            last_store_end = end
        else:
            last_load_start = start
        for r in range(a['rows']):
            first = rng.uniform(start, end)
            second = rng.uniform(first, end)
            events.append((first, seq, 0, call.instr, a, r))
            events.append((second, seq, 1, call.instr, a, r))
    staged = {}
    for _, seq, step, instr, a, r in sorted(events, key=lambda e: e[:3]):
        cols, row = a['cols'], a['row'] + r
        if instr == EB.STORE:
            base = a['offset'] + r * layout.output_pitch
            if step == 0:
                staged[seq, r] = acc[row, :cols].copy()
            else:
                memory[names['out']][base:base + cols] = np.clip(staged.pop((seq, r)), -128, 127)
        else:
            index = int(instr[-1])
            base = a['offset'] + r * layout.loads[index].pitch
            if step == 0:
                staged[seq, r] = memory[names[f'in{index}']][base:base + cols].copy()
            elif index == 0:
                acc[row, :cols] = staged.pop((seq, r))
            else:
                acc[row, :cols] += staged.pop((seq, r))


def _sum_case(count, alias, seed, kernel, layout, **kw):
    rng = np.random.default_rng(seed)
    a = rng.integers(-128, 128, count)
    b = rng.integers(-128, 128, count)
    a[:4] = [127, -128, 127, -128]
    b[:4] = [127, -128, -128, 127]
    memory = {'A': a.copy(), 'B': b.copy(), 'Y': np.zeros(count, np.int64)}
    names = {'in0': 'A', 'in1': 'B', 'out': 'Y'}
    if alias:
        names['out'] = names[alias]
    _simulate(kernel, layout, memory, names, rng, **kw)
    return np.array_equal(memory[names['out']], np.clip(a + b, -128, 127))


@pytest.mark.parametrize('alias', [None, 'in0', 'in1'])
def test_tracked_residual_is_exact_under_the_timed_model(alias):
    count = 256 * 150 + 19
    layout = flat(count, 2)
    kernel, _ = EB.plan(layout, ordering='tracked')
    for seed in range(3):
        assert _sum_case(count, alias, seed, kernel, layout)


@pytest.mark.parametrize('alias', [None, 'in0'])
def test_tracked_movement_is_exact_under_the_timed_model(alias):
    count = 256 * 140 + 7
    layout = flat(count, 1)
    kernel, proof = EB.plan(layout, ordering='tracked')
    assert proof['dynamic_completion_drains'] == 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        a = rng.integers(-128, 128, count)
        memory = {'A': a.copy(), 'Y': np.zeros(count, np.int64)}
        names = {'in0': 'A', 'out': 'A' if alias else 'Y'}
        _simulate(kernel, layout, memory, names, rng)
        assert np.array_equal(memory[names['out']], a)


def test_timed_model_detects_missing_waits():
    """The model is sensitive: tracked epochs without the waits, or without
    the seed drain, give wrong sums for some timing; drained epochs never need
    the waits."""
    count = 256 * 150 + 19
    layout = flat(count, 2)
    tracked, _ = EB.plan(layout, ordering='tracked')
    drained, _ = EB.plan(layout)
    assert not all(_sum_case(count, None, s, tracked, layout, honor_tracking=False) for s in range(3))
    no_seed_drain = replace(tracked, body=_boundary_map(
        tracked.body, lambda o: EB._call(EB.TRACK) if o.instr == EB.DRAIN else o))
    assert not all(_sum_case(count, None, s, no_seed_drain, layout) for s in range(3))
    assert all(_sum_case(count, 'in1', s, drained, layout, honor_tracking=False) for s in range(3))


def _kinds(text):
    lines = [line for line in text.splitlines() if 'asm_string = "fence"' in line
             or any(f'.insn r 123, 3, {f},' in line for f in (1, 2, 3))]
    return ['fence' if 'fence' in line else line.split('.insn r 123, 3, ')[1][0] for line in lines]


def test_tracked_residual_emission_drops_only_the_tracked_fences():
    count = 256 * 130
    tensors = {n: dict(shape=[count // 16, 16], dtype='i8', role='input') for n in 'AB'}
    tensors['Y'] = dict(shape=[count // 16, 16], dtype='i8', role='output')
    texts = {}
    for ordering in ('drained', 'tracked'):
        ctx = _context(tensors)
        lower_residual(ctx, {'lhs': 'A', 'rhs': 'B', 'dst': 'Y'},
                       dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=['relu'], output_dtype='i8',
                            elementwise_batches='on', elementwise_ordering=ordering))
        texts[ordering] = ctx.finish()
        (receipt,) = ctx.metadata['elementwise_batches']
        if ordering == 'tracked':
            assert receipt['consumed_ordering'] == 'tracked'
            assert receipt['proof']['dynamic_completion_drains'] == receipt['proof']['dynamic_batch_epochs']
            static_epochs = receipt['proof']['static_batch_epochs']
    kinds = _kinds(texts['tracked'])
    first = kinds.index('2')
    assert kinds[first:first + 4] == ['2', 'fence', '1', '3']
    assert static_epochs == 2  # the epoch loop and its static tail epoch
    assert _fences(texts['drained']) - _fences(texts['tracked']) == 2 * static_epochs
    # Default (no attribute) is the drained F1 program byte for byte.
    ctx = _context(tensors)
    lower_residual(ctx, {'lhs': 'A', 'rhs': 'B', 'dst': 'Y'},
                   dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=['relu'], output_dtype='i8',
                        elementwise_batches='on'))
    assert ctx.finish() == texts['drained']


def _fences(text):
    return text.count('asm_string = "fence"')


@pytest.mark.parametrize('src_dtype,dst_dtype,attrs', [
    ('i8', 'i8', dict(epilogue=['acc_scale'], acc_scale=0.375)),
    ('i32', 'i8', dict(epilogue=['acc_scale', 'relu'], acc_scale=0.0625)),
    ('i32', 'i32', dict(epilogue=[])),
])
def test_tracked_movement_has_no_inner_fence(src_dtype, dst_dtype, attrs):
    count = 256 * 70 + 5
    tensors = {'A': dict(shape=[count], dtype=src_dtype, role='input'),
               'Y': dict(shape=[count], dtype=dst_dtype, role='output')}
    ctx = _context(tensors)
    lower_movement(ctx, {'src': 'A', 'dst': 'Y'}, dict(attrs, output_dtype=dst_dtype, elementwise_batches='on',
                                                     elementwise_ordering='tracked'))
    kinds = _kinds(ctx.finish())
    inner = kinds[kinds.index('2'):len(kinds) - 1 - kinds[::-1].index('3')]
    assert 'fence' not in inner
    (receipt,) = ctx.metadata['elementwise_batches']
    assert receipt['proof']['dynamic_completion_drains'] == 0


def test_tracked_bias_emits_and_off_schedule_ignores_ordering():
    m, n = 64, 48
    tensors = {'S': dict(shape=[m, n], dtype='i32', role='input'), 'B': dict(shape=[n], dtype='i32', role='bias'),
               'Y': dict(shape=[m, n], dtype='i32', role='output')}
    ctx = _context(tensors)
    lower_bias(ctx, {'src': 'S', 'bias': 'B', 'dst': 'Y'},
               dict(output_dtype='i32', elementwise_batches='on', elementwise_ordering='tracked'))
    ctx.finish()
    assert ctx.metadata['elementwise_batches'][0]['consumed_ordering'] == 'tracked'
    texts = []
    for ordering in ('drained', 'tracked'):
        ctx = _context(tensors)
        lower_bias(ctx, {'src': 'S', 'bias': 'B', 'dst': 'Y'},
                   dict(output_dtype='i32', elementwise_batches='off', elementwise_ordering=ordering))
        texts.append(ctx.finish())
        assert not ctx.metadata.get('elementwise_batches')
    assert texts[0] == texts[1]


@pytest.mark.parametrize('accumulate,full', [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize('rows,cols', [(16, 16), (1, 5), (7, 16)])
def test_added_row_packing_equals_masked_packing(accumulate, full, rows, cols):
    base = isa.pack_matrix(isa.acc_addr(0, accumulate=accumulate, full=full), rows, cols)
    for row in range(0, isa.ACC_ROWS - rows + 1):
        assert base + row == isa.pack_matrix(isa.acc_addr(row, accumulate=accumulate, full=full), rows, cols)
