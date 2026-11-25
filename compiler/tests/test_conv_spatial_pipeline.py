"""Double-buffered spatial convolution pipeline: layout, admission, exact effects and ordering.

Besides the sequential functional model, every schedule is executed by an
adversarial queue model that is constrained only by the selected ordering
facts (backend/conv_ordering.json): per-queue issue release and completion
order, cross-queue overlap/disjoint waits and real drains. Reads are taken at
issue and must be unchanged at completion; writes land at completion. Random
interleavings must reproduce the exact integer convolution, and removing a
fact the pipeline relies on must be detected.
"""

from dataclasses import replace
import json
import operator
from pathlib import Path
import random

import numpy as np
import pytest

from backend import isa
from backend.context import EmissionContext
from backend.conv_input_transfers import plan_spatial_input_transfers
from backend.conv_rhs_transfers import plan_spatial_rhs_transfers
from backend.conv_spatial_panels import _emit, _prepare
from backend.conv_spatial_pipeline import (
    GROUP_WAITS, INPUT_WAITS, SpatialPipeline, emit_spatial_pipeline, ordering_admission,
    plan_spatial_pipeline, schedule_model,
)
from merlin.compile.scheduling.affine_gather_runs import plan_convolution_resident_panel
from merlin.compile.scheduling.block_schedule import Geometry
from merlin.compile.scheduling.convolution_output_groups import (
    ConvolutionPipelinedOutputGroup, plan_convolution_output_group, plan_convolution_pipelined_output_group,
)

ORDERING = json.loads((Path(__file__).resolve().parents[1] / 'backend' / 'conv_ordering.json').read_text())['ordering']


class Integers:
    """Host integer stand-in for the LLVM control builder."""

    def op(self, name, a, b, dtype='i64'):
        return {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul,
                'udiv': operator.floordiv, 'urem': operator.mod, 'and': operator.and_}[name](a, b)

    def cmp(self, name, a, b):
        a %= 1 << 64
        b %= 1 << 64
        return {'ult': operator.lt, 'ule': operator.le, 'eq': operator.eq, 'slt': operator.lt}[name](a, b)

    def select(self, predicate, yes, no):
        return yes if predicate else no

    def loop(self, start, stop, step, body):
        for index in range(start, stop, step):
            body(index)

    def branch(self, predicate, yes, no):
        (yes if predicate else no)()


def context(shape, kernel, co, *, stride=(1, 1), padding=(1, 1, 1, 1), bias=True):
    kh, kw, ci = kernel
    window_h = (shape[1] + padding[0] + padding[2] - kh) // stride[0] + 1
    window_w = (shape[2] + padding[1] + padding[3] - kw) // stride[1] + 1
    tensors = dict(
        X=dict(shape=list(shape), dtype='i8', role='input'),
        W=dict(shape=[kh * kw * ci, co], dtype='i8', role='weight'),
        Y=dict(shape=[shape[0] * window_h * window_w, co], dtype='i32', role='output'))
    attrs = dict(kernel=[kh, kw, ci, co], stride=list(stride), padding=list(padding),
                 output_dtype='i32', epilogue=['bias_add'] if bias else [])
    if bias:
        attrs['bias'] = 'B'
        tensors['B'] = dict(shape=[co], dtype='i32', role='bias')
    cb = dict(abi_version='0.1', target='gemmini', tensors=tensors,
              kernel_abi=dict(kind='whole_program', args=[
                  *[dict(tensor=n, access='read') for n in ('X', 'W', *(['B'] if bias else []))],
                  dict(tensor='Y', access='write')], outputs=['Y']), commands=[])
    return EmissionContext(cb), attrs


def prepared_for(shape, kernel, co, **kwargs):
    ctx, attrs = context(shape, kernel, co, **kwargs)
    prepared = _prepare(ctx, 'X', 'W', 'Y', attrs, allow_wide=True)
    assert prepared is not None
    return prepared


def incumbent(prepared, *, operand_rows=isa.SPAD_ROWS, max_columns=32, rows=4):
    """The complete-K panel and M group under an explicit operand capacity."""
    w = prepared.source.plan.window
    kh, kw = w.kernel
    ci = w.input_shape[-1]
    co = prepared.source.plan.output_channels
    pixels = w.input_shape[0] * w.output_spatial[0] * w.output_spatial[1]
    panel = plan_convolution_resident_panel((kh, kw, ci, co), Geometry(16, operand_rows, None, 1024, True),
                                            private_rows_owned=True, max_column_blocks=max_columns)
    group = plan_convolution_output_group(panel, pixels, max_row_blocks=rows)
    return replace(prepared, group=group, epoch=replace(prepared.epoch, max_compute_pairs=1 << 20))


def transfers(prepared, unit):
    p = prepared.source.plan
    w = p.window
    panel = prepared.group.panel
    ci = w.input_shape[-1]
    if unit != 4:
        return None, None
    inputs = plan_spatial_input_transfers(ci, w.stride[1], prepared.group.lhs_row(0), panel.rhs_base)
    full, last = divmod(p.output_channels, 16)
    phases, tail = divmod(full, panel.column_blocks)
    signatures = ([(16,) * panel.column_blocks] if phases else []) + (
        [(16,) * tail + ((last,) if last else ())] if tail or last else [])
    rhs = {s: plan_spatial_rhs_transfers(w.kernel[0], w.kernel[1], ci, prepared.rhs_pitch, panel.rhs_base, s)
           for s in signatures}
    return inputs, rhs


# ---------------------------------------------------------------------------------------------
# Recording the emitted effects
# ---------------------------------------------------------------------------------------------

def record(prepared, pipeline=None, *, unit):
    commands = []

    def lower(kind, f):
        commands.append((kind, dict(f)))

    def complete(kind, fields):
        commands.append(('fence', dict(reason=kind)))

    inputs, rhs = transfers(prepared, unit)
    if pipeline is None:
        receipt = _emit(prepared, Integers(), lower, complete, rhs, inputs, None, None)
    else:
        receipt = emit_spatial_pipeline(prepared, pipeline, Integers(), lower, complete, rhs, inputs)
    commands.append(('fence', dict(reason='final')))
    return commands, receipt


def data(prepared, seed):
    p = prepared.source.plan
    w = p.window
    batch, h, width, ci = w.input_shape
    kh, kw = w.kernel
    co = p.output_channels
    rng = np.random.default_rng(seed)
    image = rng.integers(-128, 128, (batch, h, width, ci)).astype(np.int64)
    weights = rng.integers(-128, 128, (kh * kw * ci, co)).astype(np.int64)
    bias = rng.integers(-5000, 5000, co).astype(np.int64)
    pt, pl, pb, pr = w.padding
    padded = np.pad(image, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    sh, sw = w.stride
    oh, ow = w.output_spatial
    expected = np.zeros((batch, oh, ow, co), dtype=np.int64) + (bias if prepared.attributes.get('bias') else 0)
    kernel = weights.reshape(kh, kw, ci, co)
    for y in range(kh):
        for x in range(kw):
            expected += padded[:, y:y + oh * sh:sh, x:x + ow * sw:sw] @ kernel[y, x]
    return image, weights, bias, expected.reshape(batch * oh * ow, co)


def _rows(f, base_key):
    """Local rows written/read by one effect, per 16-column block."""
    rows = set()
    for c in range(0, f['columns'], 16):
        start = f[base_key] + (c // 16) * 16
        rows.update(range(start, start + f['rows']))
    return rows


def accesses(kind, f):
    """(access name, space, rows) of every local access, as in conv_ordering.json."""
    if kind == 'load_input':
        return [('MVIN.spad_addr', 'scratchpad', _rows(f, 'local_row'))]
    if kind == 'load_weight':
        return [('MVIN2.spad_addr', 'scratchpad', _rows(f, 'local_row'))]
    if kind == 'initialize_bias':
        return [('MVIN3.spad_addr', 'accumulator', set(range(f['accumulator_row'], f['accumulator_row'] + f['rows'])))]
    if kind == 'compute':
        return [('PRELOAD.weight_spad', 'scratchpad', set(range(f['rhs_row'], f['rhs_row'] + f['depth']))),
                ('PRELOAD.c_addr', 'accumulator', set(range(f['accumulator_row'], f['accumulator_row'] + f['rows']))),
                ('COMPUTE_PRELOADED.a_spad', 'scratchpad', set(range(f['lhs_row'], f['lhs_row'] + f['rows'])))]
    if kind == 'store':
        return [('MVOUT.acc_addr', 'accumulator', set(range(f['accumulator_row'], f['accumulator_row'] + f['rows'])))]
    raise AssertionError(kind)


QUEUE = dict(load_input='load', load_weight='load', initialize_bias='load', compute='execute', store='store')
STRENGTH = {'none': 0, 'issue': 1, 'completion': 2}


def execute(prepared, commands, *, seed=None, ordering=ORDERING, operand_rows=isa.SPAD_ROWS, starve=None,
            lifo=None):
    """Run recorded effects sequentially (seed=None) or by an adversarial fact-constrained scheduler."""
    p = prepared.source.plan
    co = p.output_channels
    w = p.window
    pixels = w.input_shape[0] * w.output_spatial[0] * w.output_spatial[1]
    image, weights, bias, expected = data(prepared, 11)
    flat = image.reshape(-1)
    sp = np.full((operand_rows, 16), 1 << 40, dtype=np.int64)
    acc = np.full((1024, 16), 1 << 40, dtype=np.int64)
    out = np.full((pixels, co), 1 << 40, dtype=np.int64)
    written = np.zeros((pixels, co), dtype=int)
    hazards = []

    def read(kind, f):
        if kind == 'compute':
            a = sp[f['lhs_row']:f['lhs_row'] + f['rows'], :f['depth']].copy()
            b = sp[f['rhs_row']:f['rhs_row'] + f['depth'], :f['columns']].copy()
            return a, b
        if kind == 'store':
            return acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']].copy()
        return None

    def write(kind, f, snapshot):
        if kind == 'load_input':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    sp[f['local_row'] + (c // 16) * 16 + r, c % 16] = 0 if f['zero'] else flat[
                        f['first_element'] + r * f['row_stride_elements'] + c]
        elif kind == 'load_weight':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    sp[f['local_row'] + (c // 16) * 16 + r, c % 16] = weights[f['reduction_row'] + r, f['output_column'] + c]
        elif kind == 'initialize_bias':
            acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']] = \
                bias[f['output_column']:f['output_column'] + f['columns']]
        elif kind == 'compute':
            a, b = snapshot
            if not ((np.abs(a) < 256).all() and (np.abs(b) < 256).all()):
                hazards.append(('unwritten operand', f))
                return
            target = acc[f['accumulator_row']:f['accumulator_row'] + f['rows'], :f['columns']]
            if f['first_reduction'] and not f['bias']:
                target[...] = a @ b
            else:
                if not (np.abs(target) < 1 << 40).all():
                    hazards.append(('unseeded accumulation', f))
                    return
                target += a @ b
        elif kind == 'store':
            for r in range(f['rows']):
                for c in range(f['columns']):
                    out[f['output_row'] + r, f['output_column'] + c] = snapshot[r, c]
                    written[f['output_row'] + r, f['output_column'] + c] += 1

    if seed is None:
        for kind, f in commands:
            if kind != 'fence':
                write(kind, f, read(kind, f))
        return out, written, expected, hazards

    facts = {(r['older'], r['younger'], r['space']): r for r in ordering['cross_queue']}
    rng = random.Random(seed)
    queues = ('load', 'execute', 'store')
    cmds = []
    last_fence = -1
    for i, (kind, f) in enumerate(commands):
        if kind == 'fence':
            last_fence = i
            continue
        cmds.append(dict(index=i, kind=kind, f=f, queue=QUEUE[kind], accesses=accesses(kind, f), fence=last_fence))
    unissued = {q: [c for c in cmds if c['queue'] == q] for q in queues}
    inflight = {q: [] for q in queues}
    done = [False] * len(commands)
    for i, (kind, _) in enumerate(commands):
        done[i] = kind == 'fence'
    watermark = 0  # every command below this index has completed
    acc_seeds = []
    clock = 0

    def required(older, younger):
        need = 0
        for name_a, space_a, rows_a in older['accesses']:
            for name_b, space_b, rows_b in younger['accesses']:
                if space_a == space_b:
                    row = facts.get((name_a, name_b, space_a))
                    rule = 'none' if row is None else row['overlap' if rows_a & rows_b else 'disjoint']
                else:
                    rules = [facts[(name_a, name_b, s)]['disjoint'] for s in (space_a, space_b)
                             if (name_a, name_b, s) in facts]
                    rule = min(rules, key=STRENGTH.get) if rules else 'none'
                need = max(need, STRENGTH[rule])
        return need

    def may_issue(c):
        if watermark <= c['fence']:
            return False
        if ordering['same_queue'][c['queue']]['release'] == 'completion' and inflight[c['queue']]:
            return False
        for q in queues:
            for older in inflight[q]:
                if q != c['queue'] and required(older, c) == 2:
                    return False
            if q != c['queue']:
                for older in unissued[q]:
                    if older['index'] > c['index']:
                        break
                    if required(older, c):
                        return False
        return True

    # Per-run lane speeds; one lane (issue or completion of one queue) is
    # starved, which exposes any wait the facts do not establish.
    lanes = [(a, q) for a in ('issue', 'complete') for q in queues]
    speed = {lane: 10 ** rng.uniform(-1, 0) for lane in lanes}
    speed[starve if starve is not None else rng.choice(lanes)] = 1e-4
    youngest_first = rng.random() < 0.5 if lifo is None else lifo
    while watermark < len(commands):
        options = [('issue', q) for q in queues if unissued[q] and may_issue(unissued[q][0])]
        options += [('complete', q) for q in queues if inflight[q]]
        assert options, 'deadlock under the selected ordering facts'
        action, q = rng.choices(options, weights=[speed[o] for o in options])[0]
        clock += 1
        if action == 'issue':
            c = unissued[q].pop(0)
            c['snapshot'], c['start'] = read(c['kind'], c['f']), clock
            inflight[q].append(c)
            continue
        if ordering['completion_order'][q]['order'] == 'in_order':
            position = 0
        else:
            # Out-of-order lanes: some runs complete the youngest first, which
            # leaves older transfers in flight as long as possible.
            position = len(inflight[q]) - 1 if youngest_first else rng.randrange(len(inflight[q]))
        c = inflight[q].pop(position)
        kind, f = c['kind'], c['f']
        if kind == 'compute':
            a, b = read(kind, f)
            if not (np.array_equal(a, c['snapshot'][0]) and np.array_equal(b, c['snapshot'][1])):
                hazards.append(('operand changed in flight', f))
            rows = set(range(f['accumulator_row'], f['accumulator_row'] + f['rows']))
            if any(t > c['start'] and r & rows for t, r in acc_seeds):
                hazards.append(('accumulator seed landed during product', f))
        elif kind == 'store' and not np.array_equal(read(kind, f), c['snapshot']):
            hazards.append(('accumulator changed during store', f))
        elif kind == 'initialize_bias':
            acc_seeds.append((clock, set(range(f['accumulator_row'], f['accumulator_row'] + f['rows']))))
        write(kind, f, c['snapshot'])
        done[c['index']] = True
        while watermark < len(commands) and done[watermark]:
            watermark += 1
    return out, written, expected, hazards


# ---------------------------------------------------------------------------------------------
# Planner and admission
# ---------------------------------------------------------------------------------------------

def test_pipelined_group_windows_are_disjoint_bounded_and_refused_when_too_large():
    panel = plan_convolution_resident_panel((3, 3, 256, 256), Geometry(16, 16384, None, 1024, True),
                                            private_rows_owned=True, max_column_blocks=32)
    group = plan_convolution_pipelined_output_group(panel, 196, max_row_blocks=4, lhs_buffer_rows=64,
                                                    accumulator_buffers=2)
    assert (group.row_blocks, group.lhs_buffers, group.accumulator_buffers) == (4, 2, 2)
    seen = set()
    for buffer in range(2):
        for row in range(4):
            for col in range(panel.column_blocks):
                start = group.accumulator_row(row, col, buffer=buffer)
                assert not seen & set(range(start, start + 16))
                seen |= set(range(start, start + 16))
    assert max(seen) < 1024 and group.lhs_buffer_row(1) + 64 <= panel.rhs_base
    with pytest.raises(ValueError):
        ConvolutionPipelinedOutputGroup(panel, 5, 64, 2, 2)  # 2 x 5 x 112 ACC rows exceed 1024
    with pytest.raises(ValueError):
        ConvolutionPipelinedOutputGroup(panel, 4, 192, 2, 1)  # windows overlap the RHS panel
    with pytest.raises(ValueError):
        group.accumulator_row(0, 0, buffer=2)
    # Accumulator copies bound the live rows instead of refusing.
    wide = plan_convolution_resident_panel((3, 3, 64, 512), Geometry(16, 16384, None, 1024, True),
                                           private_rows_owned=True, max_column_blocks=32)
    assert plan_convolution_pipelined_output_group(wide, 4096, max_row_blocks=4, lhs_buffer_rows=64,
                                                   accumulator_buffers=2).row_blocks == 1
    assert plan_convolution_pipelined_output_group(panel, 196, max_row_blocks=4, lhs_buffer_rows=256) is None


def test_ordering_admission_binds_every_relied_wait():
    inputs = ordering_admission('inputs')
    groups = ordering_admission('groups')
    assert len(inputs['bound_waits']) == len(INPUT_WAITS)
    assert len(groups['bound_waits']) == len(INPUT_WAITS) + len(GROUP_WAITS)
    assert all(row['overlap'] == 'completion' for row in groups['bound_waits'])
    assert inputs['disjoint_window_preparation'] == ['issue', 'issue']


@pytest.mark.parametrize('mode', ['inputs', 'groups'])
def test_rule_keeps_bytes_and_reduces_drains_or_serialized_preparations(mode):
    prepared = incumbent(prepared_for((1, 14, 14, 256), (3, 3, 256), 256))
    pipeline = plan_spatial_pipeline(prepared, mode=mode, input_blocks=True, uniform_stores=True)
    assert type(pipeline) is SpatialPipeline and pipeline.unit == 4
    before, after = pipeline.realization['incumbent'], pipeline.realization['selected']
    assert after['requested_bytes'] == before['requested_bytes']
    assert after['phases'] == before['phases'] == 3
    assert after['adjacent_input_waits'] == 0 < before['adjacent_input_waits']
    if mode == 'groups':
        assert after['drains'] == 6 < before['drains'] == 3 * (2 + 4 * 3)
    else:
        assert after['drains'] == before['drains']
    # groups needs the uniform store group (per-store completions would drain).
    assert plan_spatial_pipeline(prepared, mode='groups', input_blocks=True, uniform_stores=False) is None


def test_second_window_only_by_fewer_columns_in_the_same_phases():
    # 3x3x64 reduction (36 tiles) with room for three complete-K N tiles and a
    # 112-row activation area: one 64-row window fits, two do not.
    rows = 112 + 36 * 3 * 16
    prepared = incumbent(prepared_for((1, 8, 8, 64), (3, 3, 64), 48), operand_rows=rows)
    assert prepared.group.panel.column_blocks == 3 and prepared.group.panel.rhs_base == 112
    # 3 N tiles: one phase; two columns would need two phases -> refused.
    assert plan_spatial_pipeline(prepared, mode='inputs', input_blocks=True, uniform_stores=True) is None
    # 5 N tiles: 3 columns -> 2 phases, 2 columns -> 3 phases -> refused.
    prepared = incumbent(prepared_for((1, 8, 8, 64), (3, 3, 64), 80), operand_rows=rows)
    assert plan_spatial_pipeline(prepared, mode='inputs', input_blocks=True, uniform_stores=True) is None
    # 4 N tiles: 3 or 2 columns both take 2 phases; 2 columns leave room.
    prepared = incumbent(prepared_for((1, 8, 8, 64), (3, 3, 64), 64), operand_rows=rows)
    pipeline = plan_spatial_pipeline(prepared, mode='inputs', input_blocks=True, uniform_stores=True)
    assert pipeline is not None and pipeline.group.panel.column_blocks == 2
    selected, before = pipeline.realization['selected'], pipeline.realization['incumbent']
    assert selected['requested_bytes'] == before['requested_bytes'] and selected['phases'] == before['phases']


# ---------------------------------------------------------------------------------------------
# Exact effects (sequential) and fact-constrained adversarial execution
# ---------------------------------------------------------------------------------------------

CASES = [
    # shape, kernel, co, stride, padding, bias, operand rows, max columns, rows, unit
    ((1, 7, 6, 64), (3, 3, 64), 40, (1, 1), (1, 1, 1, 1), True, 128 + 36 * 2 * 16, 2, 2, 4),
    ((1, 7, 6, 64), (3, 3, 64), 40, (1, 1), (1, 1, 1, 1), False, 128 + 36 * 2 * 16, 2, 3, 4),
    ((1, 9, 9, 128), (3, 3, 128), 48, (2, 2), (1, 1, 1, 1), True, 128 + 72 * 2 * 16, 2, 2, 4),
    ((2, 5, 5, 32), (3, 3, 32), 35, (2, 2), (1, 0, 1, 1), True, 32 + 18 * 2 * 16, 2, 3, 1),
    ((1, 6, 7, 24), (3, 3, 24), 20, (1, 1), (1, 1, 1, 1), False, 32 + 18 * 2 * 16, 2, 2, 1),
    ((1, 9, 5, 64), (3, 3, 64), 16, (1, 1), (1, 1, 1, 1), True, 16384, 32, 4, 4),
    ((1, 7, 6, 64), (3, 3, 64), 24, (1, 1), (1, 1, 1, 1), False, 16384, 32, 1, 4),
    ((1, 7, 6, 64), (3, 3, 64), 24, (1, 1), (1, 1, 1, 1), True, 16384, 32, 1, 4),
]


def build(case, mode):
    shape, kernel, co, stride, padding, bias, operand_rows, columns, rows, unit = case
    prepared = incumbent(prepared_for(shape, kernel, co, stride=stride, padding=padding, bias=bias),
                         operand_rows=operand_rows, max_columns=columns, rows=rows)
    if mode == 'off':
        return prepared, None
    pipeline = plan_spatial_pipeline(prepared, mode=mode, input_blocks=unit == 4, uniform_stores=True)
    assert pipeline is not None and pipeline.unit == unit
    return replace(prepared, group=pipeline.group, epoch=pipeline.epoch), pipeline


@pytest.mark.parametrize('mode', ['off', 'inputs', 'groups'])
@pytest.mark.parametrize('case', CASES)
def test_pipelined_effects_reproduce_exact_integer_convolution(case, mode):
    prepared, pipeline = build(case, mode)
    commands, receipt = record(prepared, pipeline, unit=case[-1])
    out, written, expected, hazards = execute(prepared, commands, operand_rows=case[6])
    assert not hazards
    assert (written == 1).all() and np.array_equal(out, expected)
    fences = sum(kind == 'fence' for kind, _ in commands) - 1
    model = schedule_model(prepared, column_blocks=prepared.group.panel.column_blocks,
                           row_blocks=prepared.group.row_blocks, unit=case[-1], mode=mode)
    assert fences == model['drains']
    # Serialized preparations: a preparation writing rows the previous
    # compute step read, with no drain in between.
    previous, current, loading, counted, waits = set(), set(), False, False, 0
    for kind, f in commands:
        if kind == 'fence':
            previous, current, loading = set(), set(), False
        elif kind == 'load_input':
            if not loading:
                previous, current, loading, counted = current, set(), True, False
            if not counted and _rows(f, 'local_row') & previous:
                waits, counted = waits + 1, True
        elif kind == 'compute':
            loading = False
            current |= set(range(f['lhs_row'], f['lhs_row'] + f['rows']))
    assert waits == model['adjacent_input_waits']
    assert (waits > 0) == (mode == 'off')
    if pipeline is not None:
        assert receipt['pipeline_mode'] == mode and receipt['lhs_windows'] == 2
        assert pipeline.realization['selected']['requested_bytes'] == pipeline.realization['incumbent']['requested_bytes']


@pytest.mark.parametrize('mode', ['off', 'inputs', 'groups'])
@pytest.mark.parametrize('case', [CASES[0], CASES[2], CASES[3], CASES[5], CASES[6]])
def test_fact_constrained_adversarial_execution_is_exact(case, mode):
    prepared, pipeline = build(case, mode)
    commands, _ = record(prepared, pipeline, unit=case[-1])
    for seed in range(3):
        out, written, expected, hazards = execute(prepared, commands, seed=seed, operand_rows=case[6])
        assert not hazards, hazards[:3]
        assert (written == 1).all() and np.array_equal(out, expected)


def _without(ordering, older, younger, space, rule='none'):
    mutated = json.loads(json.dumps(ordering))
    for row in mutated['cross_queue']:
        if (row['older'], row['younger'], row['space']) == (older, younger, space):
            row['overlap'] = rule
            row['disjoint'] = rule
    return mutated


@pytest.mark.parametrize('mode,fact,case', [
    ('inputs', ('COMPUTE_PRELOADED.a_spad', 'MVIN.spad_addr', 'scratchpad'), CASES[0]),
    ('groups', ('COMPUTE_PRELOADED.a_spad', 'MVIN.spad_addr', 'scratchpad'), CASES[0]),
    ('groups', ('MVOUT.acc_addr', 'PRELOAD.c_addr', 'accumulator'), CASES[-2]),
    ('groups', ('MVOUT.acc_addr', 'MVIN3.spad_addr', 'accumulator'), CASES[-1]),
    ('groups', ('PRELOAD.c_addr', 'MVOUT.acc_addr', 'accumulator'), CASES[0]),
    ('groups', ('MVIN3.spad_addr', 'PRELOAD.c_addr', 'accumulator'), CASES[-1]),
    # PRELOAD.c_addr -> MVIN3 (seed after older products of a reused copy) is
    # also implied by product -> store -> seed; it stays bound, not mutated.
])
def test_adversarial_model_detects_a_missing_relied_fact(mode, fact, case):
    prepared, pipeline = build(case, mode)
    commands, _ = record(prepared, pipeline, unit=case[-1])
    mutated = _without(ORDERING, *fact)
    policies = [((a, q), lifo) for a in ('issue', 'complete') for q in ('load', 'execute', 'store')
                for lifo in (False, True)]
    failures = 0
    for starve, lifo in policies:
        try:
            out, written, expected, hazards = execute(prepared, commands, seed=1, ordering=mutated,
                                                      operand_rows=case[6], starve=starve, lifo=lifo)
        except AssertionError:
            failures += 1
            continue
        failures += bool(hazards) or not ((written == 1).all() and np.array_equal(out, expected))
    assert failures
    # The unmutated facts admit every starved-lane policy exactly.
    for starve, lifo in policies:
        out, written, expected, hazards = execute(prepared, commands, seed=1, operand_rows=case[6],
                                                  starve=starve, lifo=lifo)
        assert not hazards and (written == 1).all() and np.array_equal(out, expected)


# ---------------------------------------------------------------------------------------------
# Lowering integration
# ---------------------------------------------------------------------------------------------

def test_lowering_selects_pipeline_only_when_knob_enabled(monkeypatch):
    import backend.conv_spatial_panels as panels
    from merlin.compile import tuning_knobs

    def run(choice):
        def fake(name, *, default, values, root=None):
            table = dict(CONV_SPATIAL_PIPELINE=choice, CONV_SPATIAL_K_SEGMENTS='drain', CONV_SPATIAL_EPOCHS='pair_m',
                         CONV_SPATIAL_GROUP_ROWS=4, CONV_INPUT_TRANSFERS='block64',
                         CONV_RHS_TRANSFERS='with_input_block64', CONV_UNIFORM_STORES='batched',
                         CONV_SOURCE_COORDINATES='output_axes')
            return table.get(name, default)
        monkeypatch.setattr(tuning_knobs, 'knob', fake)
        import backend.conv_spatial_epochs as epochs
        monkeypatch.setattr(epochs, 'knob', fake)
        ctx, attrs = context((1, 14, 14, 256), (3, 3, 256), 256)
        receipt = panels.lower(ctx, 'X', 'W', 'Y', attrs, allow_wide=True)
        ctx.finish()
        return receipt

    off = run('off')
    assert off['mechanism'] == 'flattened_spatial_convolution_panels' and 'spatial_pipeline' not in off
    inputs = run('inputs')
    assert inputs['mechanism'] == 'pipelined_spatial_convolution_panels' and inputs['pipeline_mode'] == 'inputs'
    assert inputs['uniform_stores']['static_emitted_groups'] > 0
    groups = run('groups')
    assert groups['pipeline_mode'] == 'groups' and groups['accumulator_copies'] == 2
    assert groups['uniform_stores']['mechanism'] == 'checked_pipelined_uniform_convolution_stores'
    assert groups['spatial_pipeline']['selected']['drains'] == 6
    assert groups['input_block_transfers'] is not None and groups['rhs_block_transfers']
