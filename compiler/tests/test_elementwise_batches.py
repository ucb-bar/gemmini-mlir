"""Batched standalone elementwise DMA epochs must be checked, exact and opt-in."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend import elementwise_batches as EB
from backend import isa
from backend.context import EmissionContext
from backend.elementwise import lower_bias, lower_movement, lower_residual
from merlin.sched.ir import Loop, Var, concretize, instances

ROOT = Path(__file__).resolve().parents[1]


def flat(count, loads):
    return EB.Layout(tuple(EB.Operand(count, 16) for _ in range(loads)), count, 16)


def bias_layout(m, n):
    return EB.Layout((EB.Operand(m * n, n), EB.Operand(n, 0, n)), m * n, n)


def test_knob_is_declared_and_defaults_to_the_serial_schedule():
    declared = json.loads((ROOT / 'TUNING_KNOBS.json').read_text())['knobs']['ELEMENTWISE_BATCHES']
    assert declared['values'] == ['off', 'on']
    assert json.loads((ROOT / 'tuning.json').read_text())['ELEMENTWISE_BATCHES'] == 'off'
    assert EB.selection({}) == 'off'
    with pytest.raises(EB.ElementwiseBatchError):
        EB.selection({'elementwise_batches': 'always'})


@pytest.mark.parametrize('count', [512, 100352, 256 * 65 + 37, 300, 16 * 70 + 3])
@pytest.mark.parametrize('loads', [1, 2])
def test_proof_accepts_capacity_bounded_disjoint_epochs(count, loads):
    layout = flat(count, loads)
    serial = EB.flattened_kernel(layout)
    kernel, proof = EB.plan(layout)
    assert kernel is not None, proof
    assert proof['schedule'] == 'batched'
    assert proof['max_simultaneous_accumulator_rows'] <= isa.ACC_ROWS
    assert proof['output_elements'] == count
    assert proof['dynamic_completion_drains'] < EB._drains(serial.body)
    assert proof['dynamic_completion_drains'] == (loads + 1) * proof['dynamic_batch_epochs']
    tiles = -(-count // 256)
    assert proof['dynamic_batch_epochs'] <= -(-tiles // (isa.ACC_ROWS // isa.DIM)) + 1


@pytest.mark.parametrize('m,n', [(1024, 64), (37, 2100), (200, 100), (17, 33)])
def test_proof_accepts_broadcast_column_bias_epochs(m, n):
    kernel, proof = EB.plan(bias_layout(m, n), 'column_bias', (m, n))
    assert kernel is not None, proof
    assert proof['operand_laws'] == ['identity', f'column mod {n}']
    assert proof['max_simultaneous_accumulator_rows'] <= isa.ACC_ROWS


def test_single_tile_keeps_the_serial_schedule():
    kernel, reason = EB.plan(flat(256, 2))
    assert kernel is None and 'no completion drain' in reason['batch_refusal']


def _map_rows(kernel, change):
    """Rewrite the accumulator row of every (or one phase's) DMA call."""
    def walk(body):
        out = []
        for o in body:
            if isinstance(o, Loop):
                out.append(replace(o, body=walk(o.body)))
            elif o.instr == EB.DRAIN:
                out.append(o)
            else:
                out.append(replace(o, args=tuple((k, change(o.instr, v) if k == 'row' else v) for k, v in o.args)))
        return tuple(out)
    return replace(kernel, body=walk(kernel.body))


def test_refuses_overlapping_slots_capacity_overflow_and_mismatched_readout():
    layout = flat(100352, 2)
    kernel, _ = EB.plan(layout)
    halved = _map_rows(kernel, lambda instr, row: Var('tile') * 8)
    with pytest.raises(EB.ElementwiseBatchError, match='ownership'):
        EB.check_projection(halved, layout)
    shifted = _map_rows(kernel, lambda instr, row: row + isa.ACC_ROWS // 2)
    with pytest.raises(EB.ElementwiseBatchError, match='ownership'):
        EB.check_projection(shifted, layout)
    readout = _map_rows(kernel, lambda instr, row: row + 16 if instr == EB.STORE else row)
    with pytest.raises(EB.ElementwiseBatchError, match='ownership'):
        EB.check_projection(readout, layout)
    accumulate = _map_rows(kernel, lambda instr, row: row + 16 if instr == 'ew_load1' else row)
    with pytest.raises(EB.ElementwiseBatchError, match='ownership'):
        EB.check_projection(accumulate, layout)


def test_refuses_wrong_offsets_and_lost_tiles():
    layout = flat(256 * 65 + 37, 2)
    kernel, _ = EB.plan(layout)

    def shift(body):
        out = []
        for o in body:
            if isinstance(o, Loop):
                out.append(replace(o, body=shift(o.body)))
            elif o.instr == 'ew_load1':
                out.append(replace(o, args=tuple((k, v + 16 if k == 'offset' else v) for k, v in o.args)))
            else:
                out.append(o)
        return tuple(out)
    with pytest.raises(EB.ElementwiseBatchError, match='projection'):
        EB.check_projection(replace(kernel, body=shift(kernel.body)), layout)
    with pytest.raises(EB.ElementwiseBatchError):
        EB.check_projection(replace(kernel, body=kernel.body[:-3]), layout)


def _phases(kernel):
    phases, current = [], []
    for call, env in instances(kernel):
        if call.instr == EB.DRAIN:
            phases.append(current)
            current = []
        else:
            current.append((call.instr, concretize(call, env)))
    assert not current
    return phases


def test_residual_keeps_seed_to_accumulate_drain_and_refuses_its_removal():
    layout = flat(100352, 2)
    kernel, _ = EB.plan(layout)
    for index, phase in enumerate(_phases(kernel)):
        assert {instr for instr, _ in phase} == {('ew_load0', 'ew_load1', EB.STORE)[index % 3]}
    # Fuse the seed and accumulate phases of every epoch: accumulating loads
    # could then overtake the seed load of the same rows.
    epoch = kernel.body[0]
    fused = replace(epoch, body=epoch.body[:1] + epoch.body[2:])
    with pytest.raises(EB.ElementwiseBatchError):
        EB.check_projection(replace(kernel, body=(fused,)), layout)


def _execute(kernel, layout, memory, names, rng):
    """Out-of-order phase model: commands between drains complete in any order.

    Checks that no two commands of one phase touch the same accumulator row
    or DRAM byte unless both only read it, then applies them in a random
    order. ``names`` maps the kernel's operands to physical buffers so that
    aliasing is real.
    """
    acc = np.zeros((isa.ACC_ROWS, isa.DIM), np.int64)
    phases = _phases(kernel)
    for phase in phases:
        effects = []
        for instr, a in phase:
            rows, cols, row = a['rows'], a['cols'], a['row']
            if instr == EB.STORE:
                pitch, buffer = layout.output_pitch, names['out']
            else:
                index = int(instr[-1])
                pitch, buffer = layout.loads[index].pitch, names[f'in{index}']
            dram = {(buffer, a['offset'] + r * pitch + c) for r in range(rows) for c in range(cols)}
            local = {(row + r, c) for r in range(rows) for c in range(cols)}
            effects.append((instr, a, dram, local))
        for i, (ia, _, da, la) in enumerate(effects):
            for ib, _, db, lb in effects[:i]:
                if la & lb and not (ia == ib == EB.STORE):
                    raise AssertionError('accumulator race inside one phase')
                if da & db and EB.STORE in (ia, ib):
                    raise AssertionError('DRAM race inside one phase')
        for k in rng.permutation(len(effects)):
            instr, a, dram, _ = effects[k]
            rows, cols, row = a['rows'], a['cols'], a['row']
            for r in range(rows):
                for c in range(cols):
                    if instr == EB.STORE:
                        memory[names['out']][a['offset'] + r * layout.output_pitch + c] = np.clip(acc[row + r, c], -128, 127)
                    else:
                        index = int(instr[-1])
                        value = memory[names[f'in{index}']][a['offset'] + r * layout.loads[index].pitch + c]
                        acc[row + r, c] = value if index == 0 else acc[row + r, c] + value


@pytest.mark.parametrize('alias', [None, 'in0', 'in1'])
def test_same_base_in_place_aliasing_is_exact_under_out_of_order_completion(alias):
    count = 256 * 70 + 19
    layout = flat(count, 2)
    kernel, _ = EB.plan(layout)
    rng = np.random.default_rng(7)
    a = rng.integers(-128, 128, count)
    b = rng.integers(-128, 128, count)
    expected = np.clip(a + b, -128, 127)
    memory = {'A': a.copy(), 'B': b.copy(), 'Y': np.zeros(count, np.int64)}
    names = {'in0': 'A', 'in1': 'B', 'out': 'Y'}
    if alias:
        names['out'] = names[alias]
    _execute(kernel, layout, memory, names, rng)
    assert np.array_equal(memory[names['out']], expected)


@pytest.mark.parametrize('shift', [16, 256, 256 * 3 + 5])
def test_backward_shifted_overlap_matches_the_serial_contract(shift):
    """Output starting ``shift`` elements BEFORE its source in one buffer.

    Both schedules read every element before any later write can reach it,
    so this memmove direction stays exact. Forward-shifted overlap is broken
    for the serial schedule already and remains unsupported.
    """
    count = 256 * 70 + 9
    layout = flat(count, 1)
    rng = np.random.default_rng(3)
    source = rng.integers(-128, 128, count)
    for kernel in (EB.flattened_kernel(layout), EB.plan(layout)[0]):
        memory = {'M': np.concatenate([np.zeros(shift, np.int64), source])}
        moved = replace(kernel, body=_map_offsets(kernel.body, shift, EB.LOADS[0]))
        _execute(moved, layout, memory, {'in0': 'M', 'out': 'M'}, rng)
        assert np.array_equal(memory['M'][:count], source)


def _map_offsets(body, delta, instr=EB.STORE):
    out = []
    for o in body:
        if isinstance(o, Loop):
            out.append(replace(o, body=_map_offsets(o.body, delta, instr)))
        elif o.instr == instr:
            out.append(replace(o, args=tuple((k, v + delta if k == 'offset' else v) for k, v in o.args)))
        else:
            out.append(o)
    return tuple(out)


def _context(tensors, aliases=None):
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  dict(tensor=name, access='write' if spec.get('role') == 'output' else 'read')
                  for name, spec in tensors.items()],
                  outputs=[n for n, s in tensors.items() if s.get('role') == 'output']), commands=[])
    if aliases:
        cb['params'] = dict(tensor_aliases=aliases)
    return EmissionContext(cb)


def _fences(text):
    return text.count('asm_string = "fence"')


@pytest.mark.parametrize('schedule', ['off', 'on'])
def test_residual_emission_verifies_and_reports_its_schedule(schedule):
    count = 256 * 130
    tensors = {n: dict(shape=[count // 16, 16], dtype='i8', role='input') for n in 'AB'}
    tensors['Y'] = dict(shape=[count // 16, 16], dtype='i8', role='output')
    ctx = _context(tensors)
    attrs = dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=['relu'], output_dtype='i8',
                 elementwise_batches=schedule)
    lower_residual(ctx, {'lhs': 'A', 'rhs': 'B', 'dst': 'Y'}, attrs)
    text = ctx.finish()
    receipts = ctx.metadata.get('elementwise_batches', [])
    if schedule == 'off':
        assert not receipts
        assert ctx.emitted.count(isa.FUNCT['mvin']) == 1  # one serial loop body
    else:
        (receipt,) = receipts
        assert receipt['consumed_schedule'] == 'batched'
        assert receipt['proof']['dynamic_completion_drains'] == 3 * receipt['proof']['dynamic_batch_epochs']
        assert receipt['admission']['load_completion'] == 'out_of_order'
        # Seed MVIN loop, fence, accumulating MVIN2 loop, fence, MVOUT loop, fence.
        sequence = [f for f in ctx.emitted if f in (isa.FUNCT['mvin'], isa.FUNCT['mvin2'], isa.FUNCT['mvout'])]
        assert sequence == [isa.FUNCT['mvin'], isa.FUNCT['mvin2'], isa.FUNCT['mvout']] * (len(sequence) // 3)
        order = [line for line in text.splitlines() if '.insn r 123, 3, 2,' in line or '.insn r 123, 3, 1,' in line
                 or '.insn r 123, 3, 3,' in line or 'asm_string = "fence"' in line]
        kinds = ['fence' if 'fence' in line else line.split('.insn r 123, 3, ')[1][0] for line in order]
        assert kinds[kinds.index('2'):kinds.index('2') + 6] == ['2', 'fence', '1', 'fence', '3', 'fence']
    assert _fences(text) >= 4


def test_in_place_view_is_admitted_but_shared_broadcast_storage_is_refused():
    count = 256 * 9
    # ``Bv`` is a same-base view of the output: the residual runs in place (Y == B).
    tensors = {'A': dict(shape=[count], dtype='i8', role='input'),
               'Y': dict(shape=[count], dtype='i8', role='output')}
    ctx = _context(tensors, aliases={'Bv': dict(source='Y', shape=[count], dtype='i8')})
    assert ctx.buffer('Bv') is ctx.buffer('Y')
    attrs = dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=[], output_dtype='i8', elementwise_batches='on')
    lower_residual(ctx, {'lhs': 'A', 'rhs': 'Bv', 'dst': 'Y'}, attrs)
    ctx.finish()
    assert ctx.metadata['elementwise_batches'][0]['consumed_schedule'] == 'batched'

    m, n = 64, 16
    tensors = {'S': dict(shape=[m, n], dtype='i32', role='input'),
               'Y': dict(shape=[m, n], dtype='i32', role='output')}
    ctx = _context(tensors, aliases={'C': dict(source='Y', shape=[n], dtype='i32')})
    lower_bias(ctx, {'src': 'S', 'bias': 'C', 'dst': 'Y'}, dict(output_dtype='i32', elementwise_batches='on'))
    ctx.finish()
    assert 'broadcast operand' in ctx.metadata['elementwise_batches'][0]['batch_refusal']


@pytest.mark.parametrize('src_dtype,dst_dtype,attrs', [
    ('i8', 'i8', dict(epilogue=['acc_scale'], acc_scale=0.375)),
    ('i32', 'i8', dict(epilogue=['acc_scale', 'relu'], acc_scale=0.0625)),
    ('i32', 'i32', dict(epilogue=[])),
])
def test_movement_routes_emit_verified_batches(src_dtype, dst_dtype, attrs):
    count = 256 * 70 + 5
    tensors = {'A': dict(shape=[count], dtype=src_dtype, role='input'),
               'Y': dict(shape=[count], dtype=dst_dtype, role='output')}
    ctx = _context(tensors)
    lower_movement(ctx, {'src': 'A', 'dst': 'Y'}, dict(attrs, output_dtype=dst_dtype, elementwise_batches='on'))
    ctx.finish()
    (receipt,) = ctx.metadata['elementwise_batches']
    assert receipt['proof']['dynamic_batch_epochs'] == 2
