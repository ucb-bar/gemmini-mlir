"""Opt-in capacity-bounded batches of standalone accumulator DMA tiles.

Selected by ``ELEMENTWISE_BATCHES`` (``off`` keeps the serial per-tile
schedule of ``elementwise.py`` byte for byte). The serial schedule is first
written as a counted index program whose groups are exactly today's commands::

    seed MVIN, drain, [accumulating MVIN, drain], MVOUT, drain    (row 0)

``on`` rewrites it into epochs. Every tile of an epoch owns a private
``DIM``-row accumulator slot, and an epoch never holds more slots than
``ACC_ROWS // DIM``. Each epoch is::

    all seed MVINs, drain, [all accumulating MVINs, drain], all MVOUTs, drain

The seed-to-accumulate drain is retained: loads release at issue and their
responses may return out of order (``conv_ordering.json``), so an
accumulating load must not overtake the seed of the same rows. The store
configuration is issued once by the caller and never changes inside the
program. The trailing drain completes every readout before a later epoch
reuses its slots and before a later epoch loads anything.

The schedule is checked, not only emitted (z3):

* ownership: inside each epoch every tile's seed/accumulate/readout use the
  same accumulator interval, all intervals lie inside the accumulator and
  distinct tiles' intervals are pairwise disjoint;
* projection: removing the slot offsets and re-serialising the epoch gives a
  program whose actual DMA offsets, rows and columns are in-bounds, write
  every output element exactly once (injectivity plus exact cardinality) and
  read for each output element exactly the operand element its law demands
  (``identity``: the same flattened element; ``column``: element ``d mod n``).

Aliasing contract. Epochs cover disjoint element sets in program order, and
an identity-law operand element ``x`` is read only by the tile that writes
output element ``x``. Because every load of an epoch drains before its first
store and every store drains before the next epoch's first load, an output
buffer that is the SAME buffer at the SAME base as an identity operand (in
place ``Y == B``) stays exact. Partially overlapping (shifted) source/output
storage is unsupported, exactly as for the serial schedule. A broadcast
(``column``) operand that shares storage with the output is refused here.

Tracked ordering (``ELEMENTWISE_ORDERING=tracked``; default ``drained`` keeps
every epoch exactly as above). The selected ordering record states that the
dispatch unit holds a younger MVOUT whose accumulator rows overlap an older
MVIN/MVIN2/MVIN3 until that load completes, and a younger load overlapping an
older MVOUT until that store completes (``cross_queue``: overlap
``completion``, ``tracked``), with derived descriptor extents for all four
classes. Two drains per epoch are then replaced by the explicit no-op
boundary ``ew_tracked``::

    all seed MVINs, drain, [all accumulating MVINs,] tracked, all MVOUTs, tracked

i.e. the last load phase -> readout boundary and the readout -> next epoch
boundary. The seed -> accumulate boundary stays a drain (same-queue loads
release at issue and complete out of order). The caller's completion fence
after the program closes the final epoch. The check below admits a tracked
boundary only at those two places and only with the admitted record. Every
remaining conflicting accumulator pair without a drain between them is then
ordered by the hardware: a load before an overlapping readout (direct wait),
a readout before an overlapping load (direct wait), and a load before an
overlapping load of a LATER epoch through that tile's own readout, which the
ownership proof places on the identical interval in between (load ->
readout -> load, both waits on a non-empty overlap). DRAM: a later epoch's
loads and an earlier epoch's readouts touch disjoint elements (injective
output projection and the identity law), so same-base in-place aliasing is
unaffected. Tracked programs also pack each dynamic accumulator descriptor as
``word(row 0) + row``, which equals the masked field packing because the
ownership proof bounds every row inside the 29-bit row field.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from math import prod
from pathlib import Path

from merlin.sched.ir import Call, Const, Kernel, Loop, Scaled, Sum, TensorArg, Var, as_expr
from . import isa

KNOB = 'ELEMENTWISE_BATCHES'
VALUES = ('off', 'on')
LOADS = ('ew_load0', 'ew_load1')
STORE = 'ew_store'
DRAIN = 'ew_drain'
TRACK = 'ew_tracked'
BOUNDARIES = (DRAIN, TRACK)
FIELDS = {'offset', 'row', 'rows', 'cols'}
ORDER_KNOB = 'ELEMENTWISE_ORDERING'
ORDER_VALUES = ('drained', 'tracked')


class ElementwiseBatchError(ValueError):
    pass


def selection(attributes):
    """The requested schedule; an explicit attribute overrides the tree knob."""
    value = attributes.get('elementwise_batches')
    if value is None:
        from merlin.compile.tuning_knobs import knob
        value = knob(KNOB, default='off', values=VALUES,
                     root=Path(__file__).resolve().parent.parent)
    if value not in VALUES:
        raise ElementwiseBatchError('ELEMENTWISE_BATCHES must be off or on')
    return value


def ordering_selection(attributes):
    """Epoch boundary ordering for an ``on`` schedule; attribute overrides the knob."""
    value = attributes.get('elementwise_ordering')
    if value is None:
        from merlin.compile.tuning_knobs import knob
        value = knob(ORDER_KNOB, default='drained', values=ORDER_VALUES,
                     root=Path(__file__).resolve().parent.parent)
    if value not in ORDER_VALUES:
        raise ElementwiseBatchError('ELEMENTWISE_ORDERING must be drained or tracked')
    return value


@dataclass(frozen=True)
class Operand:
    """One DMA load phase: flattened storage extent, row pitch and value law.

    ``pitch`` is the DRAM row pitch in elements (0 broadcasts one row).
    ``modulus`` 0 is the identity law; ``n`` reads element ``d mod n``.
    """
    count: int
    pitch: int
    modulus: int = 0


@dataclass(frozen=True)
class Layout:
    loads: tuple
    output_count: int
    output_pitch: int

    def __post_init__(self):
        if (not 1 <= len(self.loads) <= len(LOADS)
                or any(type(o) is not Operand for o in self.loads)
                or any(type(v) is not int for o in self.loads for v in (o.count, o.pitch, o.modulus))
                or any(o.count <= 0 or o.pitch < 0 or o.modulus < 0 for o in self.loads)
                or type(self.output_count) is not int or self.output_count <= 0
                or type(self.output_pitch) is not int or self.output_pitch <= 0):
            raise ElementwiseBatchError('elementwise batches need explicit positive static layouts')


def _call(name, **args):
    return Call(name, tuple((k, as_expr(v)) for k, v in args.items()))


def _group(layout, load_offsets, store_offset, rows, cols):
    """One serial tile: exactly the existing command order at accumulator row 0."""
    if len(load_offsets) != len(layout.loads):
        raise ElementwiseBatchError('every load phase needs one tile offset')
    body = []
    for name, offset in zip(LOADS, load_offsets):
        body += [_call(name, offset=offset, row=0, rows=rows, cols=cols), _call(DRAIN)]
    return (*body, _call(STORE, offset=store_offset, row=0, rows=rows, cols=cols), _call(DRAIN))


def _args(layout):
    return tuple(TensorArg(f'in{i}', (o.count,), 'i8', 'read') for i, o in enumerate(layout.loads)) + (
        TensorArg('out', (layout.output_count,), 'i8', 'write'),)


def flattened_kernel(layout):
    """The serial schedule of ``elementwise._tiles``: 256-element tiles, then tails."""
    count = layout.output_count
    if (layout.output_pitch != isa.DIM or any(o.pitch != isa.DIM or o.modulus or o.count != count
                                              for o in layout.loads)):
        raise ElementwiseBatchError('flattened tiles require identity operands of one extent')
    tile = isa.DIM * isa.DIM
    full = count // tile * tile
    body = []
    if full:
        t = Var('tile') * tile
        body.append(Loop('tile', full // tile, _group(layout, (t,) * len(layout.loads), t, isa.DIM, isa.DIM)))
    rows, cols = divmod(count - full, isa.DIM)
    if rows:
        body.extend(_group(layout, (Const(full),) * len(layout.loads), Const(full), rows, isa.DIM))
    if cols:
        o = Const(full + rows * isa.DIM)
        body.extend(_group(layout, (o,) * len(layout.loads), o, 1, cols))
    return Kernel('elementwise_tiles', _args(layout), tuple(body))


def column_bias_kernel(layout, m, n):
    """The serial schedule of ``elementwise.lower_bias`` (row tiles, then column tiles)."""
    if (len(layout.loads) != 2 or layout.loads[0] != Operand(m * n, n)
            or layout.loads[1] != Operand(n, 0, n) or layout.output_count != m * n
            or layout.output_pitch != n):
        raise ElementwiseBatchError('column bias tiles require the original rank-two layout')

    def row_tile(row, rows):
        body = []
        full_n = n // isa.DIM * isa.DIM
        if full_n:
            col = Var('col') * isa.DIM
            off = row * n + col
            body.append(Loop('col', full_n // isa.DIM, _group(layout, (off, col), off, rows, isa.DIM)))
        if n % isa.DIM:
            off = row * n + full_n
            body.extend(_group(layout, (off, Const(full_n)), off, rows, n % isa.DIM))
        return tuple(body)
    full_m = m // isa.DIM * isa.DIM
    body = []
    if full_m:
        body.append(Loop('row', full_m // isa.DIM, row_tile(Var('row') * isa.DIM, isa.DIM)))
    if m % isa.DIM:
        body.extend(row_tile(Const(full_m), m % isa.DIM))
    return Kernel('elementwise_column_bias_tiles', _args(layout), tuple(body))


# ---------------------------------------------------------------------------
# Batching transform
# ---------------------------------------------------------------------------

def _group_len(layout):
    return 2 * len(layout.loads) + 2


def _expected(layout):
    return [x for name in LOADS[:len(layout.loads)] for x in (name, DRAIN)] + [STORE, DRAIN]


def _sites(body):
    return sum(o.extent * _sites(o.body) if isinstance(o, Loop) else int(o.instr == STORE) for o in body)


def _drains(body):
    return sum(o.extent * _drains(o.body) if isinstance(o, Loop) else int(o.instr == DRAIN) for o in body)


def _boundaries(body):
    return sum(o.extent * _boundaries(o.body) if isinstance(o, Loop) else int(o.instr in BOUNDARIES)
               for o in body)


def _substitute(body, values):
    def expr(e):
        if isinstance(e, Var):
            return values.get(e.name, e)
        if isinstance(e, Const):
            return e
        if isinstance(e, Sum):
            return sum((expr(t) for t in e.terms), Const(0))
        if isinstance(e, Scaled):
            return expr(e.expr) * e.factor
        raise ElementwiseBatchError('unsupported batched elementwise expression')
    return tuple(replace(o, body=_substitute(o.body, values)) if isinstance(o, Loop)
                 else replace(o, args=tuple((k, expr(v)) for k, v in o.args)) for o in body)


def _batch_size(extent, count, statics, slots):
    """Fewest epochs for ``extent`` iterations of ``count`` tiles followed by
    ``statics`` single tiles (which share the static tail epoch while slots
    remain), then the smallest, i.e. most balanced, batch."""
    best = None
    for batch in range(1, min(extent, slots // count) + 1):
        full, tail = divmod(extent, batch)
        left, epochs = statics, full
        if tail:
            epochs += 1
            left -= min(left, slots - tail * count)
        key = (epochs - (-left // slots), batch)
        best = key if best is None or key < best else best
    return best[1]


def batched_kernel(kernel, layout, *, capacity_rows=None, ordering='drained'):
    """Capacity-bounded epochs of the actual serial program (or it unchanged).

    Epoch sizes are derived only from the slot bound: the fewest epochs, then
    the smallest (most balanced) batch, so no shape or name enters the rule.
    ``ordering='tracked'`` ends the last load phase and the readout phase of
    every epoch with ``ew_tracked`` instead of a drain (see module notes).
    """
    if ordering not in ORDER_VALUES:
        raise ElementwiseBatchError('unknown elementwise epoch ordering')
    capacity_rows = isa.ACC_ROWS if capacity_rows is None else capacity_rows
    g, expected = _group_len(layout), _expected(layout)
    store_at = g - 2
    phases = tuple(range(0, store_at, 2)) + (store_at,)

    def calls(body):
        for o in body:
            if isinstance(o, Loop):
                yield from calls(o.body)
            else:
                yield o
    spacing = isa.DIM
    if any(o.instr == STORE and not 0 < o.arg('rows').value <= spacing for o in calls(kernel.body)):
        raise ElementwiseBatchError('elementwise tiles exceed one accumulator slot')
    slots = capacity_rows // spacing
    if slots < 2:
        return kernel
    serial = 0

    def phase(body, k, ordinal):
        result = []
        used = 0
        at = 0
        while at < len(body):
            o = body[at]
            if isinstance(o, Loop):
                count = _sites(o.body)
                result.append(replace(o, body=phase(o.body, k, ordinal + used + Var(o.var) * count)))
                used += count * o.extent
                at += 1
                continue
            group = body[at:at + g]
            if [p.instr for p in group] != expected:
                raise ElementwiseBatchError('batching requires checked serial tile groups')
            actual = group[k]
            row = ordinal + used
            result.append(replace(actual, args=tuple(
                (key, value + row * spacing if key == 'row' else value) for key, value in actual.args)))
            used += 1
            at += g
        return tuple(result)

    def epoch(body):
        out = []
        for k in phases:
            # Only the last load phase (store_at - 2) and the readout phase
            # may end on a tracked boundary; seed -> accumulate stays drained.
            tracked = ordering == 'tracked' and k >= store_at - 2
            out += [*phase(body, k, Const(0)), _call(TRACK if tracked else DRAIN)]
        return out

    def rewrite(body):
        nonlocal serial
        if _sites(body) <= slots:
            return tuple(epoch(body))
        result = []
        at = 0
        while at < len(body):
            o = body[at]
            if not isinstance(o, Loop):
                # Consecutive static tiles share epochs up to the slot bound.
                stop = at
                while stop < len(body) and not isinstance(body[stop], Loop):
                    stop += g
                for first in range(at, stop, slots * g):
                    result.extend(epoch(body[first:min(stop, first + slots * g)]))
                at = stop
                continue
            count = _sites(o.body)
            if count > slots:
                result.append(replace(o, body=rewrite(o.body)))
            else:
                statics = 0
                while at + 1 + statics * g < len(body) and not isinstance(body[at + 1 + statics * g], Loop):
                    statics += 1
                batch = _batch_size(o.extent, count, statics, slots)
                full, tail = divmod(o.extent, batch)
                name = f'ew_batch_{serial}'
                serial += 1
                if full:
                    part = _substitute(o.body, {o.var: Var(name) * batch + Var(o.var)})
                    result.append(Loop(name, full, tuple(epoch((Loop(o.var, batch, part),)))))
                if tail:
                    part = _substitute(o.body, {o.var: Const(full * batch) + Var(o.var)})
                    rest = (Loop(o.var, tail, part),)
                    # Following static tiles join the static tail epoch while
                    # its slots remain; order of disjoint tiles is unchanged.
                    while (at + 1 < len(body) and not isinstance(body[at + 1], Loop)
                           and _sites(rest) < slots):
                        rest += tuple(body[at + 1:at + 1 + g])
                        at += g
                    result.extend(epoch(rest))
            at += 1
        return tuple(result)

    attrs = (('elementwise_schedule', 'batched'),)
    if ordering == 'tracked':
        attrs += (('elementwise_ordering', 'tracked'),)
    candidate = replace(kernel, body=rewrite(kernel.body), attrs=attrs)
    return candidate if _drains(candidate.body) < _drains(kernel.body) else kernel


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _z3_expr(z3, e, env):
    if isinstance(e, Const):
        return z3.IntVal(e.value)
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, Sum):
        return sum((_z3_expr(z3, t, env) for t in e.terms), z3.IntVal(0))
    if isinstance(e, Scaled):
        return _z3_expr(z3, e.expr, env) * e.factor
    raise ElementwiseBatchError('unsupported elementwise address expression')


def _const(call, key):
    value = call.arg(key)
    if not isinstance(value, Const):
        raise ElementwiseBatchError('elementwise tile extent became dynamic')
    return value.value


def check_projection(kernel, layout):
    """Prove the serial program is exactly the elementwise operation on its storage."""
    if dict(kernel.attrs).get('elementwise_schedule') == 'batched':
        return check_batched(kernel, layout)
    import z3
    if kernel.args != _args(layout):
        raise ElementwiseBatchError('elementwise storage boundary changed')
    g, expected = _group_len(layout), _expected(layout)
    sites = []

    def walk(body, scope):
        at = 0
        while at < len(body):
            o = body[at]
            if isinstance(o, Loop):
                if (o.var in dict(scope) or o.extent <= 0 or o.iter_args or o.yields or o.results):
                    raise ElementwiseBatchError('invalid elementwise counted loop')
                walk(o.body, scope + ((o.var, o.extent),))
                at += 1
                continue
            group = body[at:at + g]
            if len(group) != g or [c.instr for c in group] != expected:
                raise ElementwiseBatchError('elementwise local ownership or command order changed')
            dma = [c for c in group if c.instr != DRAIN]
            if any(set(dict(c.args)) != FIELDS for c in dma) or any(c.args for c in group if c.instr == DRAIN):
                raise ElementwiseBatchError('unexpected elementwise DMA descriptor fields')
            rows, cols = _const(dma[-1], 'rows'), _const(dma[-1], 'cols')
            if (not 0 < rows <= isa.DIM or not 0 < cols <= isa.DIM
                    or any(_const(c, 'rows') != rows or _const(c, 'cols') != cols or _const(c, 'row') != 0
                           for c in dma)):
                raise ElementwiseBatchError('elementwise descriptor/local footprint mismatch')
            sites.append((tuple(dma), scope, rows, cols))
            at += g
    walk(kernel.body, ())
    if not sites or sum(prod(n for _, n in s) * r * c for _, s, r, c in sites) != layout.output_count:
        raise ElementwiseBatchError('elementwise transferred element count differs from output')
    queries = 0

    def check(conditions, bad):
        nonlocal queries
        solver = z3.Solver()
        solver.set(timeout=10000)
        solver.add(*conditions, bad)
        queries += 1
        status = solver.check()
        if status != z3.unsat:
            raise ElementwiseBatchError('elementwise address projection not proved: ' + str(status))

    def event(site, label):
        dma, scope, rows, cols = site
        env = {v: z3.Int(f'{label}_{v}') for v, _ in scope}
        r, c = z3.Int(label + '_row'), z3.Int(label + '_col')
        bounds = [b for v, n in scope for b in (env[v] >= 0, env[v] < n)] + [r >= 0, r < rows, c >= 0, c < cols]
        dst = _z3_expr(z3, dma[-1].arg('offset'), env) + r * layout.output_pitch + c
        srcs = [_z3_expr(z3, call.arg('offset'), env) + r * o.pitch + c for call, o in zip(dma, layout.loads)]
        return bounds, dst, srcs, tuple(env[v] for v, _ in scope) + (r, c)
    for i, site in enumerate(sites):
        bounds, dst, srcs, _ = event(site, f'a{i}')
        bad = [dst < 0, dst >= layout.output_count]
        for src, operand in zip(srcs, layout.loads):
            law = dst if not operand.modulus else dst % operand.modulus
            bad += [src < 0, src >= operand.count, src != law]
        check(bounds, z3.Or(*bad))
        for j, other in enumerate(sites[:i + 1]):
            lhs, mine, _, ids = event(site, f'a{i}')
            rhs, theirs, _, other_ids = event(other, f'b{j}')
            distinct = z3.Or(*(a != b for a, b in zip(ids, other_ids))) if i == j else z3.BoolVal(True)
            check(lhs + rhs, z3.And(mine == theirs, distinct))
    return dict(schema='gemmini.elementwise_tile_projection.v1', kernel_sha256=kernel.digest(),
                solver_queries=queries, output_elements=layout.output_count,
                actual_dma_sites=len(sites), load_phases=len(layout.loads),
                dynamic_tiles=sum(prod(n for _, n in scope) for _, scope, _, _ in sites),
                operand_laws=['identity' if not o.modulus else f'column mod {o.modulus}' for o in layout.loads],
                coverage='in-bounds injective output addresses with exact output cardinality',
                ownership='serial: every load, then readout, fully drains before row reuse')


def check_batched(kernel, layout):
    """Prove epoch ownership, then project the epochs onto a serial program.

    Every phase ends on a boundary call. A drain is always admissible. The
    tracked boundary ``ew_tracked`` is admitted only when the kernel declares
    tracked ordering, the selected ordering record grants the accumulator
    load/readout waits (``tracked_admission``), and it ends the last load
    phase (before the readout) or the readout phase. A load phase followed by
    another load phase must end on a drain.
    """
    import z3
    nphases = len(layout.loads) + 1
    names = list(LOADS[:len(layout.loads)]) + [STORE]
    queries = epochs = max_rows = 0
    ordering = dict(kernel.attrs).get('elementwise_ordering', 'drained')
    if ordering not in ORDER_VALUES:
        raise ElementwiseBatchError('unknown elementwise epoch ordering')
    tracked_gate = tracked_admission() if ordering == 'tracked' else None
    terminators = {DRAIN: 0, TRACK: 0}

    def prove(bounds, bad):
        nonlocal queries
        solver = z3.Solver()
        solver.set(timeout=10000)
        solver.add(*bounds, bad)
        queries += 1
        status = solver.check()
        if status != z3.unsat:
            raise ElementwiseBatchError('batched accumulator ownership not proved: ' + str(status))

    def has_drain(o):
        return any(has_drain(x) for x in o.body) if isinstance(o, Loop) else o.instr in BOUNDARIES

    def zip_phases(parts, inner, outer, sites):
        if len({len(p) for p in parts}) != 1:
            raise ElementwiseBatchError('batched DMA phase structures differ')
        result = []
        for items in zip(*parts, strict=True):
            head = items[0]
            if isinstance(head, Loop):
                if any(not isinstance(x, Loop) or (x.var, x.extent) != (head.var, head.extent)
                       or x.iter_args or x.yields or x.results for x in items):
                    raise ElementwiseBatchError('batched DMA counted domains differ')
                if head.var in dict(inner + outer) or head.extent <= 0:
                    raise ElementwiseBatchError('invalid batched DMA loop domain')
                result.append(replace(head, body=zip_phases(
                    [x.body for x in items], inner + ((head.var, head.extent),), outer, sites)))
                continue
            if (any(not isinstance(x, Call) for x in items) or [x.instr for x in items] != names
                    or any(set(dict(x.args)) != FIELDS for x in items)):
                raise ElementwiseBatchError('batched DMA descriptors do not match')
            rows, cols = _const(head, 'rows'), _const(head, 'cols')
            if not 0 < rows <= isa.DIM or any(_const(x, 'rows') != rows or _const(x, 'cols') != cols
                                             for x in items):
                raise ElementwiseBatchError('invalid batch footprint')
            sites.append((items, inner, rows))
            # Physical ownership is proved below; the serial projection keeps
            # every external offset, row and column count unchanged.
            for x in items:
                result += [replace(x, args=tuple((k, Const(0) if k == 'row' else v) for k, v in x.args)),
                           _call(DRAIN)]
        return result

    def walk(body, outer):
        nonlocal epochs, max_rows
        result = []
        at = 0
        while at < len(body):
            o = body[at]
            if isinstance(o, Loop) and has_drain(o):
                if o.var in dict(outer) or o.extent <= 0 or o.iter_args or o.yields or o.results:
                    raise ElementwiseBatchError('invalid batch outer loop')
                result.append(replace(o, body=walk(o.body, outer + ((o.var, o.extent),))))
                at += 1
                continue
            parts = []
            for _ in range(nphases):
                stop = at
                while stop < len(body) and not has_drain(body[stop]):
                    stop += 1
                if stop == at or stop >= len(body) or not isinstance(body[stop], Call):
                    raise ElementwiseBatchError('every batch phase must complete with a full drain')
                end = body[stop]
                if end.args:
                    raise ElementwiseBatchError('unexpected elementwise boundary operands')
                if end.instr == TRACK and (tracked_gate is None or len(parts) < nphases - 2):
                    raise ElementwiseBatchError('tracked boundary needs admitted ordering and a load/readout '
                                                'phase edge; every batch phase must otherwise complete with a full drain')
                terminators[end.instr] += 1
                parts.append(body[at:stop])
                at = stop + 1
            sites = []
            normalized = zip_phases(parts, (), outer, sites)
            epochs += 1
            live = sum(prod(n for _, n in scope) * rows for _, scope, rows in sites)
            if live > isa.ACC_ROWS:
                raise ElementwiseBatchError('batch live rows exceed selected accumulator capacity')
            max_rows = max(max_rows, live)

            def event(site, label):
                items, scope, rows = site
                env = {v: z3.Int('outer_' + v) for v, _ in outer}
                env.update({v: z3.Int(f'{label}_{v}') for v, _ in scope})
                bounds = [b for v, n in outer + scope for b in (env[v] >= 0, env[v] < n)]
                locals_ = [_z3_expr(z3, x.arg('row'), env) for x in items]
                return bounds, locals_, tuple(env[v] for v, _ in scope), rows
            for i, site in enumerate(sites):
                bounds, locals_, ids, rows = event(site, 'a')
                local = locals_[0]
                prove(bounds, z3.Or(local < 0, local + rows > isa.ACC_ROWS,
                                    *(other != local for other in locals_[1:])))
                for j, other in enumerate(sites[:i + 1]):
                    bs, theirs, other_ids, other_rows = event(other, 'b')
                    different = z3.Or(*(a != b for a, b in zip(ids, other_ids))) if i == j else z3.BoolVal(True)
                    prove(bounds + bs, z3.And(different, local < theirs[0] + other_rows, theirs[0] < local + rows))
            result.extend(normalized)
        return tuple(result)
    normalized = replace(kernel, body=walk(kernel.body, ()), attrs=())
    proof = check_projection(normalized, layout)
    receipt = {**proof, 'kernel_sha256': kernel.digest(), 'logical_projection_sha256': normalized.digest(),
               'schedule': 'batched', 'physical_ownership_solver_queries': queries, 'static_batch_epochs': epochs,
               'max_simultaneous_accumulator_rows': max_rows, 'selected_accumulator_rows': isa.ACC_ROWS,
               'dynamic_completion_drains': _drains(kernel.body),
               'dynamic_batch_epochs': _boundaries(kernel.body) // nphases,
               'ownership': ('pairwise disjoint accumulator slots; all seed loads drain; all accumulating '
                             'loads drain; matched readouts under one store configuration; drain before reuse'),
               'alias_contract': ('same-base storage shared with an identity operand is exact; '
                                  'shifted partial overlap is unsupported')}
    if ordering == 'tracked':
        receipt.update(
            ordering='tracked', static_tracked_boundaries=terminators[TRACK],
            static_drain_boundaries=terminators[DRAIN],
            dynamic_tracked_boundaries=_boundaries(kernel.body) - _drains(kernel.body),
            tracked_admission=tracked_gate,
            ownership=('pairwise disjoint accumulator slots inside each epoch; every load phase but the last '
                       'drains; last load -> readout and readout -> next epoch use the admitted overlap '
                       'waits; each tile reads out exactly the interval its loads wrote, so a later '
                       'overlapping load waits on that readout; the caller drain closes the program'),
            row_packing='descriptor word(row 0) + row; proved 0 <= row and row + rows <= accumulator rows')
    return receipt


# ---------------------------------------------------------------------------
# Hardware ordering admission
# ---------------------------------------------------------------------------

def admission():
    """Queue facts this schedule relies on, from the pinned public ordering record."""
    record = json.loads(Path(__file__).with_name('conv_ordering.json').read_text())
    ordering = record['ordering']
    digest = hashlib.sha256(json.dumps(ordering, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (digest != 'ce5fade2537a00f0fca7a56a3e80b19391da5b35c87621dd878773195a540780'
            or ordering.get('status') != 'derived'
            or record['base_facts_sha256'] != 'b8ff28edc096392cec356f9fececdf17ba70cd3e4b02e6c5931aedc43bb117af'):
        raise ElementwiseBatchError('elementwise batching requires selected public ordering facts')
    queues = {}
    for row in ordering['funct_queue']:
        if 'by_code' in row:
            queues.update({('config', int(k)): v for k, v in row['by_code'].items()})
        elif 'funct' in row:
            queues[row['funct']] = row['queue']
    if (queues.get(isa.FUNCT['mvin']) != 'load' or queues.get(isa.FUNCT['mvin2']) != 'load'
            or queues.get(isa.FUNCT['mvout']) != 'store'
            or queues.get(('config', 1)) != 'load' or queues.get(('config', 2)) != 'store'):
        raise ElementwiseBatchError('elementwise batching lacks the selected queue assignment')
    for lane in ('load', 'store'):
        entry = record['finite_entries'][lane]
        if entry.get('status') != 'derived' or type(entry.get('value')) is not int or entry['value'] < 1:
            raise ElementwiseBatchError('elementwise batching lacks finite queue progress')
    load_order = ordering['completion_order']['load']['order']
    load_release = ordering['same_queue']['load']['release']
    return dict(ordering_sha256=digest, base_facts_sha256=record['base_facts_sha256'],
                load_release=load_release, load_completion=load_order,
                finite_load_entries=record['finite_entries']['load']['value'],
                finite_store_entries=record['finite_entries']['store']['value'],
                seed_accumulate_drain=('required and retained' if load_order != 'in_order' or load_release == 'issue'
                                       else 'retained'),
                store_configuration='one unchanged CONFIG_ST before the program; none inside it',
                store_completion='not assumed; a full drain ends every epoch',
                accumulator_capacity_rows=isa.ACC_ROWS)


TRACKED_LOADS = ('MVIN.spad_addr', 'MVIN2.spad_addr', 'MVIN3.spad_addr')
TRACKED_STORE = 'MVOUT.acc_addr'


def tracked_admission():
    """Accumulator overlap waits the tracked boundaries rely on, from the pinned record.

    Both directions between every load class and MVOUT must be ``completion``
    waits on overlap that the dispatch tracks (``tracked``), with derived
    descriptor extents for all four classes. Nothing here relaxes the
    same-queue load facts: seed -> accumulate stays a drain.
    """
    gate = admission()
    record = json.loads(Path(__file__).with_name('conv_ordering.json').read_text())
    ordering = record['ordering']
    cross = {(r['older'], r['younger'], r['space']): r for r in ordering['cross_queue']}
    waits = []
    for load in TRACKED_LOADS:
        for older, younger in ((load, TRACKED_STORE), (TRACKED_STORE, load)):
            row = cross.get((older, younger, 'accumulator'), {})
            if row.get('overlap') != 'completion' or row.get('tracked') is not True:
                raise ElementwiseBatchError('tracked elementwise ordering lacks the accumulator overlap wait '
                                            + repr((older, younger)))
            waits.append(row)
    extents = ordering['extents']
    if any(extents.get(name, {}).get('status') != 'derived' or extents[name].get('space') is None
           for name in TRACKED_LOADS + (TRACKED_STORE,)):
        raise ElementwiseBatchError('tracked elementwise ordering lacks derived descriptor extents')
    return dict(ordering_sha256=gate['ordering_sha256'], base_facts_sha256=gate['base_facts_sha256'],
                accumulator_waits=waits,
                extents_status={name: extents[name]['status'] for name in TRACKED_LOADS + (TRACKED_STORE,)},
                seed_accumulate='drain retained (same-queue loads: release ' + gate['load_release']
                                + ', completion ' + gate['load_completion'] + ')',
                final_completion='caller drain immediately after the program')


@lru_cache(maxsize=128)
def _plan(layout, shape_key, ordering='drained'):
    kind, extra = shape_key
    serial = flattened_kernel(layout) if kind == 'flat' else column_bias_kernel(layout, *extra)
    check_projection(serial, layout)
    if ordering == 'tracked':
        try:
            tracked_admission()
        except ElementwiseBatchError as error:
            return None, dict(batch_refusal=str(error))
    candidate = batched_kernel(serial, layout, ordering=ordering)
    if candidate is serial:
        return None, dict(batch_refusal='batching removes no completion drain')
    try:
        proof = check_projection(candidate, layout)
    except ElementwiseBatchError as error:
        return None, dict(batch_refusal=str(error))
    return candidate, proof


def plan(layout, kind='flat', extra=(), ordering='drained'):
    """``(kernel, proof)`` for an admitted batched schedule, else ``(None, reason)``."""
    if ordering not in ORDER_VALUES:
        raise ElementwiseBatchError('ELEMENTWISE_ORDERING must be drained or tracked')
    if ordering == 'drained':
        return _plan(layout, (kind, tuple(extra)))
    return _plan(layout, (kind, tuple(extra)), ordering)


def emit(ctx, kernel, loads, store, *, full_readout=False):
    """Emit the checked program. ``loads`` are ``(tensor, channel)`` in phase order."""
    from merlin.compile.scheduling.llvm_program import FnBuilderIndexAdapter, emit_index_program
    fb = ctx.fb
    bridge = FnBuilderIndexAdapter(fb)
    tracked = dict(kernel.attrs).get('elementwise_ordering') == 'tracked'

    def lower(name, args):
        if name == DRAIN:
            ctx.fence()
            return
        if name == TRACK:
            if not tracked:
                raise ElementwiseBatchError('tracked boundary in a drained program')
            return  # The admitted overlap waits order this boundary; no instruction.
        row = args['row']
        dynamic = not isinstance(row, int)
        if tracked and dynamic:
            # check_batched proved 0 <= row and row + rows <= ACC_ROWS < 2**29,
            # so adding the row to the row-0 word equals the masked packing.
            rows, cols = args['rows'], args['cols']
            if type(rows) is not int or type(cols) is not int:
                raise ElementwiseBatchError('tracked descriptor packing needs static extents')
            if name in LOADS:
                phase = LOADS.index(name)
                tensor, channel = loads[phase]
                word = isa.pack_matrix(isa.acc_addr(0, accumulate=phase > 0), rows, cols)
                funct, dram = isa.mvin(ctx.ptr(tensor, args['offset']), 0, channel=channel)[:2]
            elif name == STORE:
                word = isa.pack_matrix(isa.acc_addr(0, full=full_readout), rows, cols)
                funct, dram = isa.mvout(ctx.ptr(store, args['offset']), 0)[:2]
            else:
                raise ElementwiseBatchError('unknown checked elementwise operation')
            if word & ((1 << 29) - 1) or not 0 <= word < 1 << 63:
                raise ElementwiseBatchError('tracked descriptor packing has no free row field')
            ctx.emit(funct, dram, fb.add_i(fb.const(word), row))
            return
        if name in LOADS:
            phase = LOADS.index(name)
            tensor, channel = loads[phase]
            addr = isa.acc_addr(row, accumulate=phase > 0, fb=fb if dynamic else None)
            ctx.emit(*isa.mvin(ctx.ptr(tensor, args['offset']), addr, rows=args['rows'], cols=args['cols'],
                               channel=channel, fb=fb if dynamic else None))
        elif name == STORE:
            addr = isa.acc_addr(row, full=full_readout, fb=fb if dynamic else None)
            ctx.emit(*isa.mvout(ctx.ptr(store, args['offset']), addr, rows=args['rows'], cols=args['cols'],
                                fb=fb if dynamic else None))
        else:
            raise ElementwiseBatchError('unknown checked elementwise operation')
    return emit_index_program(kernel, bridge, lower)


def try_emit(ctx, attributes, layout, loads, store, *, full_readout=False, kind='flat', extra=()):
    """Emit the batched route when selected and admitted; return its receipt or None.

    Nothing is emitted when this returns None, so the caller's serial schedule
    remains the exact baseline.
    """
    if selection(attributes) != 'on':
        return None
    modular = [tensor for (tensor, _), operand in zip(loads, layout.loads) if operand.modulus]
    if any(ctx.buffer(tensor) is ctx.buffer(store) for tensor in modular):
        ctx.metadata.setdefault('elementwise_batches', []).append(dict(
            output=store, batch_refusal='broadcast operand shares output storage'))
        return None
    ordering = ordering_selection(attributes)
    kernel, proof = plan(layout, kind, extra, ordering)
    if kernel is None:
        ctx.metadata.setdefault('elementwise_batches', []).append(dict(output=store, **proof))
        return None
    gate = admission()
    emission = emit(ctx, kernel, loads, store, full_readout=full_readout)
    receipt = dict(output=store, proof=proof, admission=gate, emission=emission,
                   kernel_sha256=kernel.digest(), requested_schedule='on', consumed_schedule='batched')
    if ordering == 'tracked':
        receipt.update(requested_ordering='tracked', consumed_ordering='tracked')
    ctx.metadata.setdefault('elementwise_batches', []).append(receipt)
    return receipt
