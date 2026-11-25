"""Double-buffered input preparation and pipelined output groups for spatial panels.

The complete-K spatial panel prepares one activation window, consumes it with
every N product, then overwrites the same window for the next ky/kx/channel
step. The selected local WAR law orders that overwrite after the consuming
compute completes, so every input preparation waits for the preceding
compute and every compute then waits for its own preparation: transport and
contraction alternate. Spatial groups are further separated by full drains
after bias initialization, after the group reduction, and after the readout.

``inputs`` alternates two disjoint activation windows below the unchanged
resident RHS panel. Consecutive preparations never touch the window their
immediately preceding consumer reads; reuse two steps later relies on exactly
the local WAR completion law the incumbent already uses for every step. The
original group drains, group size, reduction order and readout are unchanged.

``groups`` additionally alternates two disjoint copies of the group's
accumulator tiles between consecutive spatial groups and removes the
per-group drains. Group g+1's bias seed and products proceed while group g's
uniform stores are issued, one row block at a time, after each of group
g+1's row blocks. Reuse of an accumulator copy two groups later is ordered by
the selected accumulator RAW/WAR/WAW completion facts (seed->product,
product->store, store->seed, store->product, product->seed); the identical
uniform CONFIG_ST enters the in-order store lane. RHS preparation, phase
last-use and final drains remain.

Neither mode changes requested DRAM bytes, per-tile reduction order, seeds or
epilogue. Selection is general: ``inputs`` applies when two activation windows
fit below a complete-K panel with the same phase count; ``groups`` also needs
two accumulator copies (fewer live row blocks if necessary) and the uniform
store group. No shape, layer or model name participates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

from merlin.compile.scheduling.affine_gather_runs import (
    ConvolutionResidentPanel, plan_convolution_resident_panel,
)
from merlin.compile.scheduling.block_schedule import Geometry
from merlin.compile.scheduling.convolution_output_groups import (
    ConvolutionOutputGroup, ConvolutionPipelinedOutputGroup, plan_convolution_pipelined_output_group,
)

from . import isa

MODES = ('inputs', 'groups')
_ORDERING_SHA256 = 'ce5fade2537a00f0fca7a56a3e80b19391da5b35c87621dd878773195a540780'
_BASE_FACTS_SHA256 = 'b8ff28edc096392cec356f9fececdf17ba70cd3e4b02e6c5931aedc43bb117af'

# (older access, younger access, space, purpose). Every row must order an
# overlapping younger access after the older one's completion.
INPUT_WAITS = (
    ('COMPUTE_PRELOADED.a_spad', 'MVIN.spad_addr', 'scratchpad', 'input window reuse after its consumer (WAR)'),
    ('COMPUTE_ACCUMULATE.a_spad', 'MVIN.spad_addr', 'scratchpad', 'input window reuse after its consumer (WAR)'),
    ('MVIN.spad_addr', 'COMPUTE_PRELOADED.a_spad', 'scratchpad', 'consumer after its input preparation (RAW)'),
    ('MVIN.spad_addr', 'COMPUTE_ACCUMULATE.a_spad', 'scratchpad', 'consumer after its input preparation (RAW)'),
)
GROUP_WAITS = (
    ('MVIN3.spad_addr', 'PRELOAD.c_addr', 'accumulator', 'products after their bias seed (RAW)'),
    ('PRELOAD.c_addr', 'MVIN3.spad_addr', 'accumulator', 'seed of a reused copy after older products (WAW)'),
    ('MVOUT.acc_addr', 'MVIN3.spad_addr', 'accumulator', 'seed of a reused copy after older stores (WAR)'),
    ('PRELOAD.c_addr', 'MVOUT.acc_addr', 'accumulator', 'stores after the final products (RAW)'),
    ('MVOUT.acc_addr', 'PRELOAD.c_addr', 'accumulator', 'products of a reused copy after older stores (WAR)'),
)


def _ordering():
    record = json.loads(Path(__file__).with_name('conv_ordering.json').read_text())
    ordering = record['ordering']
    digest = hashlib.sha256(json.dumps(ordering, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (digest != _ORDERING_SHA256 or ordering.get('status') != 'derived'
            or record['base_facts_sha256'] != _BASE_FACTS_SHA256):
        raise ValueError('spatial pipeline requires the selected public ordering facts')
    return record, ordering, digest


def ordering_admission(mode):
    """Bind every dependency the pipelined schedule relies on to a derived row."""
    if mode not in MODES:
        raise ValueError('spatial pipeline mode must be inputs or groups')
    record, ordering, digest = _ordering()
    cross = {(r['older'], r['younger'], r['space']): r for r in ordering['cross_queue']}
    bound = []
    for older, younger, space, purpose in INPUT_WAITS + (GROUP_WAITS if mode == 'groups' else ()):
        row = cross.get((older, younger, space), {})
        # tracked=None with a disjoint completion wait is conservative: the
        # younger access waits even without address discrimination.
        if row.get('overlap') != 'completion' or not (
                row.get('tracked') is True or row.get('disjoint') == 'completion'):
            raise ValueError('spatial pipeline lacks completion wait: ' + repr((older, younger, space)))
        bound.append(dict(row, purpose=purpose))
    queues = {}
    for row in ordering['funct_queue']:
        if 'by_code' in row:
            queues.update({('config', int(k)): v for k, v in row['by_code'].items()})
        elif 'funct' in row:
            queues[row['funct']] = row['queue']
    if (ordering['completion_order']['execute']['order'] != 'in_order'
            or queues.get(isa.FUNCT['mvin']) != 'load' or queues.get(isa.FUNCT['mvin3']) != 'load'):
        raise ValueError('spatial pipeline lacks ordered execute lane or input lanes')
    if mode == 'groups' and (
            ordering['completion_order']['store']['order'] != 'in_order'
            or ordering['same_queue']['store']['release'] != 'completion'
            or queues.get(isa.FUNCT['mvout']) != 'store' or queues.get(('config', 2)) != 'store'):
        raise ValueError('pipelined groups lack ordered store lane and store configuration')
    for lane in ('load', 'execute', 'store'):
        entry = record['finite_entries'][lane]
        if entry.get('status') != 'derived' or type(entry.get('value')) is not int or entry['value'] < 1:
            raise ValueError('spatial pipeline lacks finite queue progress')
    # Not a correctness premise: the reason the alternate window overlaps.
    overlap_basis = [cross.get((older, 'MVIN.spad_addr', 'scratchpad'), {}).get('disjoint')
                     for older in ('COMPUTE_PRELOADED.a_spad', 'COMPUTE_ACCUMULATE.a_spad')]
    return dict(ordering_sha256=digest, base_facts_sha256=record['base_facts_sha256'],
                bound_waits=bound, disjoint_window_preparation=overlap_basis,
                execute_completion='in_order', load_completion=ordering['completion_order']['load']['order'],
                store_completion=ordering['completion_order']['store']['order'],
                finite_entries={k: record['finite_entries'][k]['value'] for k in ('load', 'execute', 'store')})


def _steps_per_tap(ci, unit):
    return ci // (unit * isa.DIM) if unit == 4 else (ci + isa.DIM - 1) // isa.DIM


def schedule_model(prepared, *, column_blocks, row_blocks, unit, mode):
    """Static requested-byte, drain and serialized-preparation model.

    ``adjacent_input_waits`` counts input preparations whose destination
    window is read by the immediately preceding compute step with no drain in
    between, i.e. preparations the selected WAR law serializes behind compute.
    """
    from .conv_spatial_segments import requested_traffic
    traffic = requested_traffic(prepared, column_blocks=column_blocks, row_blocks=row_blocks)
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    tiles = (batch * oh * ow + isa.DIM - 1) // isa.DIM
    phases, groups = traffic['phases'], traffic['spatial_groups']
    preparations = phases * tiles * kh * kw * _steps_per_tap(ci, unit)
    seeded = 1 if p.bias else 0
    if mode == 'off':
        drains = traffic['drains']
        waits = preparations - phases * groups
    elif mode == 'inputs':
        drains = traffic['drains']
        waits = 0
    else:
        drains = phases * 2
        waits = 0
    return dict(traffic, mode=mode, input_preparations=preparations, adjacent_input_waits=waits,
                drains=drains, per_group_drains=0 if mode == 'groups' else 2 + seeded,
                lhs_windows=1 if mode == 'off' else 2, accumulator_copies=2 if mode == 'groups' else 1,
                overlapped_group_readouts=phases * (groups - 1) if mode == 'groups' else 0)


@dataclass(frozen=True)
class SpatialPipeline:
    mode: str
    group: ConvolutionPipelinedOutputGroup
    epoch: object
    unit: int
    realization: dict


def plan_spatial_pipeline(prepared, *, mode, input_blocks, uniform_stores):
    """Read-only admission; ``None`` keeps the incumbent schedule unchanged."""
    if mode not in MODES:
        raise ValueError('spatial pipeline mode must be inputs or groups')
    if type(input_blocks) is not bool or type(uniform_stores) is not bool:
        raise ValueError('explicit input-block and uniform-store choices required')
    group = prepared.group
    if type(group) is not ConvolutionOutputGroup or type(group.panel) is not ConvolutionResidentPanel:
        return None
    if mode == 'groups' and not uniform_stores:
        # Per-store configuration completions would drain every group anyway.
        return None
    group.__post_init__()
    panel = group.panel
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    co = p.output_channels
    try:
        admission = ordering_admission(mode)
    except (KeyError, TypeError, ValueError):
        return None
    from .conv_input_transfers import plan_spatial_input_transfers
    unit = 4 if input_blocks and plan_spatial_input_transfers(ci, w.stride[1], 0, panel.rhs_base) else 1
    lhs_rows = unit * isa.DIM
    tiles = (co + isa.DIM - 1) // isa.DIM
    phases = (tiles + panel.column_blocks - 1) // panel.column_blocks
    chosen = panel
    if 2 * lhs_rows > panel.rhs_base:
        # Make room for the second window only by retaining fewer N tiles in
        # the same number of phases: requested bytes are unchanged.
        chosen = None
        geometry = Geometry(isa.DIM, panel.operand_capacity_rows, None, panel.accumulator_capacity_rows, True)
        for blocks in range(panel.column_blocks - 1, 0, -1):
            if (tiles + blocks - 1) // blocks != phases:
                break
            candidate = plan_convolution_resident_panel((kh, kw, ci, co), geometry,
                                                        private_rows_owned=True, max_column_blocks=blocks)
            if candidate is not None and 2 * lhs_rows <= candidate.rhs_base:
                chosen = candidate
                break
        if chosen is None:
            return None
    if unit == 4:
        first = plan_spatial_input_transfers(ci, w.stride[1], 0, chosen.rhs_base)
        second = plan_spatial_input_transfers(ci, w.stride[1], lhs_rows, chosen.rhs_base)
        if (first is None or second is None
                or first.realization['actual_kernel_sha256'] != second.realization['actual_kernel_sha256']):
            return None
    pipelined = plan_convolution_pipelined_output_group(chosen, pixels, max_row_blocks=group.row_blocks,
        lhs_buffer_rows=lhs_rows, lhs_buffers=2, accumulator_buffers=2 if mode == 'groups' else 1)
    if pipelined is None:
        return None
    if mode == 'inputs' and pipelined.row_blocks != group.row_blocks:
        return None
    extent = pipelined.row_blocks * isa.DIM
    groups = (pixels + extent - 1) // extent
    per_group = chosen.reduction_tiles * chosen.column_blocks * pipelined.row_blocks
    pairs = per_group * (groups if mode == 'groups' else 1)
    if not 1 < max(2, pairs) < 1 << 30:
        return None
    # Issued-work bound between full drains, as for the shared M group: a
    # power of two over the selected law's RAW/WAR, ordered-pair and finite
    # queue premises. No queue capacity or extra hardware is inferred.
    epoch = replace(prepared.epoch, max_compute_pairs=max(2, 1 << pairs.bit_length()))
    epoch.require(max(2, pairs))
    before = schedule_model(prepared, column_blocks=panel.column_blocks, row_blocks=group.row_blocks,
                            unit=unit, mode='off')
    after = schedule_model(prepared, column_blocks=chosen.column_blocks, row_blocks=pipelined.row_blocks,
                           unit=unit, mode=mode)
    if after['requested_bytes'] > before['requested_bytes'] or after['drains'] > before['drains']:
        return None
    if (after['requested_bytes'], after['drains'], after['adjacent_input_waits']) >= (
            before['requested_bytes'], before['drains'], before['adjacent_input_waits']):
        return None
    realization = dict(
        mechanism='checked_double_buffered_spatial_convolution_pipeline', mode=mode,
        source_sha256=prepared.source.identity, input_unit_tiles=unit,
        pipelined_output_group=asdict(pipelined), selected_compute_law=asdict(epoch),
        max_issued_compute_pairs=pairs, ordering=admission, incumbent=before, selected=after,
        rule=('no more requested bytes and no more drains than the complete-K incumbent, and strictly '
              'fewer drains or serialized input preparations'),
        input_ownership=('two disjoint activation windows alternate between consecutive preparations; '
                         'reuse two steps later ordered after its consumer by the selected local WAR law'),
        accumulator_ownership=('two disjoint accumulator copies alternate between consecutive spatial groups; '
                               'reuse ordered by selected seed/product/store completion facts'
                               if mode == 'groups' else
                               'original disjoint group M/N cells live until real group completion and stores'),
        reduction_order='every output tile: original ky/kx/channel order after its original seed',
        completion=('RHS preparation, phase last-use and final drains; per-group drains removed'
                    if mode == 'groups' else
                    'all original RHS/initializer/group-reduction/output-last-use/phase/final drains'),
        readout=('identical uniform CONFIG_ST in the in-order store lane; group g stores issued one row block '
                 'at a time after group g+1 row blocks; last group before the phase drain'
                 if mode == 'groups' else 'unchanged original group readout'))
    return SpatialPipeline(mode, pipelined, epoch, unit, realization)


class PipelinedUniformStores:
    """Uniform-configuration stores of one row block of a pipelined group.

    Checks each actual batch against the pipelined group's accumulator copy and
    the original output rectangles; no per-store completion is emitted.
    """

    def __init__(self, prepared, dtype):
        from .conv_uniform_stores import prepare_uniform_stores
        from .dense_ready import uniform_store_command
        group = prepared.group
        if type(group) is not ConvolutionPipelinedOutputGroup or group.accumulator_buffers != 2:
            raise ValueError('pipelined stores require the pipelined two-copy output group')
        group.__post_init__()
        # Same scale/epilogue/alias eligibility as the original uniform group.
        if prepare_uniform_stores(replace(prepared, group=ConvolutionOutputGroup(group.panel, 1)), dtype) is None:
            raise ValueError('pipelined stores require the uniform convolution store eligibility')
        self.prepared, self.dtype = prepared, dtype
        self.command = uniform_store_command(prepared.attributes, prepared.output_pitch, dtype)
        self.report = dict(mechanism='checked_pipelined_uniform_convolution_stores',
            source_identity=prepared.source.identity, output_group=asdict(group),
            actual_config_st_words=self.command, static_emitted_batches=0, static_emitted_stores=0,
            maximum_stores_per_batch=0,
            source_and_addresses='same actual output rectangles and store_tile encoder; no data arithmetic',
            completion='no per-store or per-group drain; phase last-use and final drains retained',
            execution='identical CONFIG_ST then ordered stores in the in-order store lane')

    def check(self, outputs, row_block, buffer):
        from .conv_uniform_stores import _offset
        group = self.prepared.group
        panel = group.panel
        outputs = tuple(outputs)
        active = len(outputs)
        required = {'output_row', 'output_column', 'rows', 'columns', 'accumulator_row'}
        if not 0 < active <= panel.column_blocks or any(set(out) != required for out in outputs):
            raise ValueError('pipelined store batch differs from one original row-block output tile set')
        first = outputs[0]
        for n, out in enumerate(outputs):
            rows, cols, acc = (out[key] for key in ('rows', 'columns', 'accumulator_row'))
            if (any(type(v) is not int for v in (rows, cols, acc))
                    or not 0 < rows <= panel.tile or not 0 < cols <= panel.tile
                    or acc != group.accumulator_row(row_block, n, active_column_blocks=active, buffer=buffer)
                    or rows != first['rows'] or (n + 1 < active and cols != panel.tile)
                    or not _offset(out['output_row'], first['output_row'], 0)
                    or not _offset(out['output_column'], first['output_column'], n * panel.tile)):
                raise ValueError('pipelined store batch changes rectangles or accumulator ownership')
        return outputs

    def emit(self, ctx, dst, outputs, row_block, buffer):
        from .conv_uniform_stores import _Terminal
        from .dense_readout import store_tile
        outputs = self.check(outputs, row_block, buffer)
        if ctx.spec(dst)['dtype'] != self.dtype:
            raise ValueError('pipelined store output dtype changed')
        for i, out in enumerate(outputs):
            terminal = _Terminal(ctx, self.command, i == 0)
            store_tile(terminal, dst, out['accumulator_row'], out['rows'], out['columns'],
                       self.prepared.output_pitch, out['output_row'], out['output_column'],
                       self.prepared.attributes, completion=terminal.complete)
            terminal.finish()
        self.report['static_emitted_batches'] += 1
        self.report['static_emitted_stores'] += len(outputs)
        self.report['maximum_stores_per_batch'] = max(self.report['maximum_stores_per_batch'], len(outputs))


def emit_spatial_pipeline(prepared, pipeline, builder, lower, complete, rhs_transfers=None,
                          input_transfers=None, source_coordinates=None, store_group=None, store_batch=None):
    """Consume the pipelined group artifacts with the original target effects.

    ``store_group(outputs)`` is the unchanged readout of ``inputs`` mode.
    ``store_batch(outputs, row_block, buffer)`` stores one row block of a
    pipelined group in ``groups`` mode. Without them every store is lowered.
    """
    from .conv_spatial_panels import _input_fragments, _predicate_and
    if type(pipeline) is not SpatialPipeline or pipeline.mode not in MODES:
        raise ValueError('spatial pipeline requires its checked admission')
    mode = pipeline.mode
    group = prepared.group
    if type(group) is not ConvolutionPipelinedOutputGroup or group != pipeline.group:
        raise ValueError('spatial pipeline requires its admitted pipelined output group')
    group.__post_init__()
    prepared.gather.__post_init__()
    panel = group.panel
    unit = 4 if input_transfers is not None else 1
    if unit != pipeline.unit or group.lhs_buffer_rows != unit * isa.DIM or group.lhs_buffers != 2:
        raise ValueError('spatial pipeline input preparation differs from its admitted windows')
    if group.accumulator_buffers != (2 if mode == 'groups' else 1):
        raise ValueError('spatial pipeline accumulator copies differ from its mode')
    if mode == 'groups' and store_group is not None:
        raise ValueError('pipelined groups store row blocks, not complete groups')
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    chunks = panel.channel_tiles
    if unit == 4 and (ci % 64 or chunks * isa.DIM != ci):
        raise ValueError('four-tile input preparation requires whole 64-channel units')
    per_tap = _steps_per_tap(ci, unit)
    steps = kh * kw * per_tap
    window_rows = group.lhs_buffer_rows

    def input_fragments(first, count, ky, kx, channel, depth, transfer):
        if source_coordinates is None:
            return _input_fragments(prepared, builder, first, count, ky, kx, channel, depth, transfer)
        from .conv_source_panels import emit_source_input_fragments
        return emit_source_input_fragments(source_coordinates, prepared, builder,
                                           first, count, ky, kx, channel, depth, transfer)

    def phase(column, widths):
        active = len(widths)

        def locations(ky, kx, chunk):
            tap = builder.op('add', builder.op('mul', ky, kw), kx)
            return builder.op('add', builder.op('mul', tap, chunks), chunk)

        def weights(ky, kx, chunk, depth):
            slot = locations(ky, kx, chunk)
            start = builder.op('add', builder.op('mul', builder.op('add', builder.op('mul', ky, kw), kx), ci),
                               builder.op('mul', chunk, isa.DIM))
            for n, columns in enumerate(widths):
                lower('load_weight', dict(reduction_row=start, output_column=builder.op('add', column, n * isa.DIM),
                    local_row=builder.op('add', panel.rhs_base,
                        builder.op('mul', builder.op('add', builder.op('mul', slot, active), n), isa.DIM)),
                    rows=depth, columns=columns))

        transfer_plan = (rhs_transfers or {}).get(widths)
        if transfer_plan is None:
            def y(ky):
                def x(kx):
                    full, tail = divmod(ci, isa.DIM)
                    if full:
                        builder.loop(0, full, 1, lambda c: weights(ky, kx, c, isa.DIM))
                    if tail:
                        weights(ky, kx, full, tail)
                builder.loop(0, kw, 1, x)
            builder.loop(0, kh, 1, y)
        else:
            transfer_plan.emit(builder, lower, column)
        complete('spatial_phase_rhs_ready', {})

        def output_tiles(first, rows, row_block, buffer):
            return tuple(dict(output_row=first, output_column=builder.op('add', column, n * isa.DIM),
                rows=rows, columns=columns,
                accumulator_row=group.accumulator_row(row_block, n, active_column_blocks=active, buffer=buffer))
                for n, columns in enumerate(widths))

        def compute(ky, kx, chunk, depth, lhs, block):
            slot = locations(ky, kx, chunk)
            initial = _predicate_and(builder, builder.cmp('eq', ky, 0), builder.cmp('eq', kx, 0))
            initial = _predicate_and(builder, initial, builder.cmp('eq', chunk, 0))
            for n, out in enumerate(block):
                lower('compute', dict(out, lhs_row=lhs,
                    rhs_row=builder.op('add', panel.rhs_base,
                        builder.op('mul', builder.op('add', builder.op('mul', slot, active), n), isa.DIM)),
                    depth=depth, first_reduction=initial, bias=p.bias, fresh_weights=True))

        def row_block(start, rows, block, parity):
            """All original K steps of one M tile; windows alternate per step."""
            def y(ky):
                def x(kx):
                    def step(g, depth=isa.DIM):
                        index = builder.op('add', builder.op('mul', builder.op('add',
                            builder.op('mul', ky, kw), kx), per_tap), g)
                        if parity:
                            index = builder.op('add', index, parity)
                        offset = builder.op('mul', builder.op('urem', index, 2), window_rows)

                        def shifted(f):
                            return dict(f, local_row=builder.op('add', f['local_row'], offset))
                        if unit == 4:
                            chunk = builder.op('mul', g, 4)
                            input_fragments(start, rows, ky, kx, builder.op('mul', chunk, isa.DIM), isa.DIM,
                                            lambda f: input_transfers.emit(builder, lower, shifted(f)))
                            for tile in range(4):
                                compute(ky, kx, builder.op('add', chunk, tile), isa.DIM,
                                        builder.op('add', offset, group.lhs_row(0) + tile * isa.DIM), block)
                        else:
                            input_fragments(start, rows, ky, kx, builder.op('mul', g, isa.DIM), depth,
                                            lambda f: lower('load_input', shifted(f)))
                            compute(ky, kx, g, depth, builder.op('add', offset, group.lhs_row(0)), block)
                    if unit == 4:
                        builder.loop(0, ci // 64, 1, step)
                    else:
                        full, tail = divmod(ci, isa.DIM)
                        if full:
                            builder.loop(0, full, 1, step)
                        if tail:
                            step(full, tail)
                builder.loop(0, kw, 1, x)
            builder.loop(0, kh, 1, y)

        def tiles_of(first, counts):
            return tuple((first if i == 0 else builder.op('add', first, i * isa.DIM), rows)
                         for i, rows in enumerate(counts))

        def seed(outputs):
            if p.bias:
                for block in outputs:
                    for out in block:
                        lower('initialize_bias', out)

        extent = group.row_blocks * isa.DIM
        full, tail = divmod(pixels, extent)
        full_counts = (isa.DIM,) * group.row_blocks
        tail_counts = ()
        if tail:
            whole, last = divmod(tail, isa.DIM)
            tail_counts = (isa.DIM,) * whole + ((last,) if last else ())

        if mode == 'inputs':
            def spatial_group(first, counts):
                prepared.epoch.require(max(2, panel.reduction_tiles * active * len(counts)))
                tiles = tiles_of(first, counts)
                outputs = tuple(output_tiles(start, rows, i, 0) for i, (start, rows) in enumerate(tiles))
                seed(outputs)
                if p.bias:
                    complete('spatial_initializer_ready', {})
                for i, ((start, rows), block) in enumerate(zip(tiles, outputs)):
                    row_block(start, rows, block, (i * steps) % 2)
                complete('spatial_group_reduction_epoch_complete', {})
                flat = tuple(out for block in outputs for out in block)
                if store_group is None:
                    for out in flat:
                        lower('store', out)
                else:
                    store_group(flat)
                complete('spatial_output_last_use', {})
            if full:
                builder.loop(0, full, 1, lambda m: spatial_group(builder.op('mul', m, extent), full_counts))
            if tail:
                spatial_group(full * extent, tail_counts)
            complete('spatial_phase_rhs_last_use', {})
            return

        groups = full + (1 if tail else 0)
        prepared.epoch.require(max(2, panel.reduction_tiles * active * group.row_blocks * groups))

        class Pending:
            """Stores of one finished group, each row block issued exactly once."""
            def __init__(self, outputs, buffer, guard=None):
                self.outputs, self.buffer, self.guard, self.issued = outputs, buffer, guard, set()

            def issue(self, r):
                if r in self.issued or not 0 <= r < len(self.outputs):
                    raise ValueError('pipelined readout repeats or exceeds a group row block')
                self.issued.add(r)
                block = self.outputs[r]

                def go():
                    if store_batch is None:
                        for out in block:
                            lower('store', out)
                    else:
                        store_batch(block, r, self.buffer)
                if self.guard is None:
                    go()
                else:
                    builder.branch(self.guard, go, lambda: None)

            def finish(self):
                for r in range(len(self.outputs)):
                    if r not in self.issued:
                        self.issue(r)
                if self.issued != set(range(len(self.outputs))):
                    raise ValueError('pipelined readout misses a group row block')

        def outputs_of(first, counts, buffer):
            return tuple(output_tiles(start, rows, i, buffer)
                         for i, (start, rows) in enumerate(tiles_of(first, counts)))

        def spatial_group(first, counts, buffer, pending):
            """Seed, then every row block's products; the previous group's
            row-block stores follow each of this group's row blocks."""
            tiles = tiles_of(first, counts)
            outputs = outputs_of(first, counts, buffer)
            seed(outputs)
            base = (buffer * group.row_blocks * steps) % 2
            for i, ((start, rows), block) in enumerate(zip(tiles, outputs)):
                row_block(start, rows, block, (base + i * steps) % 2)
                if pending is not None and i < len(pending.outputs):
                    pending.issue(i)
            if pending is not None:
                pending.finish()
            return outputs

        pairs, odd = divmod(full, 2)
        pending = None
        if pairs:
            def pair(m):
                first = builder.op('mul', m, 2 * extent)
                previous = Pending(outputs_of(builder.op('sub', first, extent), full_counts, 1), 1,
                                   guard=builder.cmp('ult', 0, m))
                current = Pending(spatial_group(first, full_counts, 0, previous), 0)
                spatial_group(builder.op('add', first, extent), full_counts, 1, current)
            builder.loop(0, pairs, 1, pair)
            pending = Pending(outputs_of((2 * pairs - 1) * extent, full_counts, 1), 1)
        index = 2 * pairs
        if odd:
            pending = Pending(spatial_group(index * extent, full_counts, 0, pending), 0)
            index += 1
        if tail:
            buffer = index % 2
            pending = Pending(spatial_group(full * extent, tail_counts, buffer, pending), buffer)
        if pending is not None:
            pending.finish()
        complete('spatial_phase_rhs_last_use', {})

    full_columns, last_columns = divmod(p.output_channels, isa.DIM)
    phases, tail = divmod(full_columns, panel.column_blocks)
    if phases:
        builder.loop(0, phases, 1, lambda n: phase(
            builder.op('mul', n, panel.column_blocks * isa.DIM), (isa.DIM,) * panel.column_blocks))
    widths = (isa.DIM,) * tail + ((last_columns,) if last_columns else ())
    if widths:
        phase(phases * panel.column_blocks * isa.DIM, widths)
    return dict(mechanism='pipelined_spatial_convolution_panels', pipeline_mode=mode,
        source_sha256=prepared.source.identity,
        original_output_hw=[oh, ow], m_rows=isa.DIM, spatial_tiles=(pixels + isa.DIM - 1) // isa.DIM,
        original_row_tiles=batch * oh * ((ow + isa.DIM - 1) // isa.DIM),
        rhs_rows=panel.rhs_rows, rhs_base=panel.rhs_base, n_phase_tiles=panel.column_blocks,
        accumulator_rows=panel.accumulator_rows * group.row_blocks * group.accumulator_buffers,
        row_blocks=group.row_blocks, lhs_windows=group.lhs_buffers, lhs_window_rows=group.lhs_buffer_rows,
        accumulator_copies=group.accumulator_buffers,
        reduction_order=['kernel_y', 'kernel_x', 'input_channel'],
        gather='shared padded-coordinate row/image fragments; disjoint zero/valid/zero DMA bands; '
               'alternating activation windows',
        completion=pipeline.realization['completion'],
        compute_epoch=asdict(prepared.epoch),
        max_actual_compute_pairs_per_epoch=pipeline.realization['max_issued_compute_pairs'],
        max_input_transfers_per_k=isa.DIM,
        physical_mapping_verified=False, target_execution=False, timing=None)
