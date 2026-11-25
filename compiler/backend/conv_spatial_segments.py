"""Reduction-segmented resident spatial convolution panels.

The complete-K resident panel keeps every reduction tile of one N phase in the
operand store, so operand capacity bounds the live output columns. When the
reduction is long, few columns fit and every N phase re-gathers the complete
im2col input. This alternative bounds live columns by accumulator capacity
instead: every row_blocks x column_blocks output tile of a group keeps its
partial sum in the accumulator while RHS rows and gathered input arrive one K
segment at a time. Each output tile still receives its products in the original
ky/kx/channel order after the original bias/zero seed, and the unchanged
terminal readout applies the original epilogue after its complete reduction.

Selection is a general traffic rule: among capacity-legal candidates take the
one with the fewest requested DRAM bytes, and only when that is strictly fewer
than the incumbent complete-K schedule requests. No shape, layer or model name
participates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from merlin.compile.scheduling.affine_gather_runs import (
    ConvolutionResidentPanel, plan_convolution_segmented_panel,
)
from merlin.compile.scheduling.block_schedule import Geometry
from merlin.compile.scheduling.convolution_output_groups import (
    ConvolutionSegmentedOutputGroup, plan_convolution_segmented_output_group,
)

from . import isa

MODES = ('drain', 'overlap')
# Same explicit compiler expansion budget as the complete-K panel admission.
MAX_COLUMN_BLOCKS = 32


def _valid_input_elements(window):
    """Elements one complete im2col gather reads from memory; zero bands read none."""
    batch, h, w, ci = window.input_shape
    kh, kw = window.kernel
    sh, sw = window.stride
    dh, dw = window.dilation
    pt, pl, _, _ = window.padding
    oh, ow = window.output_spatial
    rows = sum(1 for y in range(oh) for k in range(kh) if 0 <= y * sh + k * dh - pt < h)
    cols = sum(1 for x in range(ow) for k in range(kw) if 0 <= x * sw + k * dw - pl < w)
    return batch * rows * cols * ci


def requested_traffic(prepared, *, column_blocks, row_blocks, segments=None, mode=None):
    """Static requested-byte and completion model of one schedule.

    ``segments=None`` describes the incumbent complete-K panel: each N phase
    loads its RHS once and gathers the complete input once. A segmented
    schedule loads the complete RHS once per spatial group and gathers the
    complete input once per N phase. Bias seeds and outputs are equal for both
    and are reported, not used to discriminate.
    """
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    co = p.output_channels
    tiles = (co + isa.DIM - 1) // isa.DIM
    phases = (tiles + column_blocks - 1) // column_blocks
    groups = (pixels + row_blocks * isa.DIM - 1) // (row_blocks * isa.DIM)
    reduction = kh * kw * ci
    rhs = reduction * co * (1 if segments is None else groups)
    gathered = _valid_input_elements(w) * phases
    bias = pixels * co * 4 if prepared.attributes.get('bias') else 0
    output = pixels * co * (1 if prepared.attributes.get('output_dtype', 'i8') == 'i8' else 4)
    seeded = 1 if p.bias else 0
    if segments is None:
        # phase RHS ready, per group initializer/reduction/output last use, phase last use
        drains = phases * (2 + groups * (2 + seeded))
    else:
        # per group: initializer+first segment, (drain mode) each later segment,
        # reduction complete and output last use
        drains = phases * groups * (3 + (segments - 1 if mode == 'drain' else 0))
    return dict(phases=phases, spatial_groups=groups, live_column_tiles=column_blocks,
                row_blocks=row_blocks, accumulator_rows_used=row_blocks * column_blocks * isa.DIM,
                input_gathers=phases, rhs_loads=1 if segments is None else groups,
                rhs_bytes=rhs, input_bytes=gathered, bias_bytes=bias, output_bytes=output,
                requested_bytes=rhs + gathered + bias + output, drains=drains,
                segments=segments)


@dataclass(frozen=True)
class SpatialKSegments:
    group: ConvolutionSegmentedOutputGroup
    epoch: object
    mode: str
    incumbent: dict
    selected: dict
    realization: dict


def plan_spatial_k_segments(prepared, *, mode, max_row_blocks, input_blocks):
    """Read-only selection; ``None`` keeps the incumbent complete-K schedule."""
    if mode not in MODES:
        raise ValueError('K segmentation mode must be drain or overlap')
    if type(max_row_blocks) is not int or max_row_blocks <= 0 or type(input_blocks) is not bool:
        raise ValueError('positive explicit live-row bound and input block choice required')
    group = prepared.group
    panel = group.panel
    if type(panel) is not ConvolutionResidentPanel:
        return None
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    co = p.output_channels
    # Four-tile input preparation needs four whole channel tiles per unit;
    # the same admission plan_spatial_input_transfers applies.
    unit = 4 if input_blocks and ci >= 64 and ci % 64 == 0 else 1
    incumbent = requested_traffic(prepared, column_blocks=panel.column_blocks,
                                  row_blocks=group.row_blocks)
    geometry = Geometry(isa.DIM, isa.SPAD_ROWS, None, isa.ACC_ROWS, True)
    candidates = []
    for rows in range(1, max_row_blocks + 1):
        segmented = plan_convolution_segmented_panel((kh, kw, ci, co), geometry,
            private_rows_owned=True, row_blocks=rows, lhs_rows=max(rows, unit) * isa.DIM,
            segment_unit=unit, buffers=2 if mode == 'overlap' else 1,
            max_column_blocks=MAX_COLUMN_BLOCKS)
        if segmented is None:
            continue
        candidate = plan_convolution_segmented_output_group(segmented, pixels, row_blocks=rows)
        if candidate.row_blocks != rows:
            continue  # a smaller live-row candidate already covers this extent
        traffic = requested_traffic(prepared, column_blocks=segmented.column_blocks,
            row_blocks=rows, segments=segmented.segments, mode=mode)
        candidates.append(((traffic['requested_bytes'], traffic['drains'], rows), candidate, traffic))
    if not candidates:
        return None
    _, chosen, traffic = min(candidates, key=lambda row: row[0])
    if traffic['requested_bytes'] >= incumbent['requested_bytes']:
        return None
    segmented = chosen.panel
    span = segmented.reduction_tiles if mode == 'overlap' else segmented.segment_tiles
    pairs = span * segmented.column_blocks * chosen.row_blocks
    # Same issued-work treatment as the shared M group: a power-of-two issue
    # bound over the selected law's RAW/WAR, ordered-pair and finite-queue
    # premises. No queue capacity or extra hardware is inferred.
    epoch = replace(prepared.epoch, max_compute_pairs=max(2, 1 << pairs.bit_length()))
    epoch.require(max(2, pairs))
    realization = dict(
        mechanism='k_segmented_resident_spatial_convolution_panels', mode=mode,
        source_sha256=prepared.source.identity, segment_unit_tiles=unit,
        segmented_output_group=asdict(chosen), selected_compute_law=asdict(epoch),
        max_issued_compute_pairs=pairs, incumbent=incumbent, selected=traffic,
        candidates=[row[2] for row in candidates],
        rule='fewest requested bytes among capacity-legal live-row candidates; '
             'selected only when strictly fewer than the complete-K incumbent',
        reduction_order='every output tile: original ky/kx/channel order after its original seed',
        accumulator_ownership='disjoint group M/N partial sums live until real group completion and original stores',
        rhs_ownership=('double-buffered K segments; next segment load ordered after prior readers by the '
                       'selected local WAR completion law' if mode == 'overlap' else
                       'single K segment buffer; real drain after every segment preparation'),
        completion='initializer+first-segment preparation, reduction epoch, output last use'
                   + (', every segment preparation' if mode == 'drain' else '') + ' drains')
    return SpatialKSegments(chosen, epoch, mode, incumbent, traffic, realization)


def plan_segment_rhs_transfers(prepared, widths_list):
    """Block DMA per segment buffer; each segment is one contiguous K interval."""
    from .conv_rhs_transfers import plan_spatial_rhs_transfers
    panel = prepared.group.panel
    plans = {}
    for widths in widths_list:
        per_buffer = tuple(plan_spatial_rhs_transfers(1, 1, panel.segment_tiles * isa.DIM,
            prepared.rhs_pitch, panel.buffer_base(b), widths) for b in range(panel.buffers))
        plans[widths] = per_buffer if all(x is not None for x in per_buffer) else None
    return plans


def _add(builder, a, b):
    if type(a) is int and type(b) is int:
        return a + b
    if type(b) is int and b == 0:
        return a
    return builder.op('add', a, b)


def _mul(builder, a, b):
    if type(a) is int and type(b) is int:
        return a * b
    return builder.op('mul', a, b)


def emit_k_segments(prepared, builder, lower, complete, rhs_transfers=None, input_transfers=None,
                    source_coordinates=None, store_group=None, *, mode):
    """Consume the segmented panel/group artifacts with the original effects."""
    from .conv_spatial_panels import _input_fragments, _predicate_and
    if mode not in MODES:
        raise ValueError('K segmentation mode must be drain or overlap')
    prepared.gather.__post_init__()
    group = prepared.group
    if type(group) is not ConvolutionSegmentedOutputGroup:
        raise ValueError('K segmentation requires its checked segmented output group')
    group.__post_init__()
    panel = group.panel
    if panel.buffers != (2 if mode == 'overlap' and panel.segments > 1 else 1):
        raise ValueError('K segmentation mode differs from its admitted buffer count')
    p = prepared.source.plan
    w = p.window
    batch, _, _, ci = w.input_shape
    kh, kw = w.kernel
    oh, ow = w.output_spatial
    pixels = batch * oh * ow
    chunks = panel.channel_tiles
    seg = panel.segment_tiles
    unit = 4 if input_transfers is not None else 1
    if ci != chunks * isa.DIM or seg % unit or chunks % unit:
        raise ValueError('K segments must hold whole original input-channel units')
    lhs = group.lhs_row(0)

    def readout(outputs):
        if store_group is None:
            for out in outputs:
                lower('store', out)
        else:
            store_group(tuple(outputs))

    def input_fragments(first, count, ky, kx, channel, depth, transfer):
        if source_coordinates is None:
            return _input_fragments(prepared, builder, first, count, ky, kx, channel, depth, transfer)
        from .conv_source_panels import emit_source_input_fragments
        return emit_source_input_fragments(source_coordinates, prepared, builder,
            first, count, ky, kx, channel, depth, transfer)

    def phase(column, widths):
        active = len(widths)
        transfer_plan = (rhs_transfers or {}).get(widths)

        def load_segment(segment, buffer):
            base = panel.buffer_base(buffer)
            offset = _mul(builder, segment, seg * isa.DIM)
            if transfer_plan is None:
                def slot(s):
                    for n, columns in enumerate(widths):
                        lower('load_weight', dict(
                            reduction_row=_add(builder, offset, builder.op('mul', s, isa.DIM)),
                            output_column=builder.op('add', column, n * isa.DIM),
                            local_row=builder.op('add', base, builder.op('mul',
                                builder.op('add', builder.op('mul', s, active), n), isa.DIM)),
                            rows=isa.DIM, columns=columns))
                builder.loop(0, seg, 1, slot)
            else:
                transfer_plan[buffer].emit(builder, lambda kind, f: lower(kind, dict(
                    f, reduction_row=_add(builder, f['reduction_row'], offset))), column)

        def load_any(segment):
            if type(segment) is int or panel.buffers == 1:
                load_segment(segment, segment % panel.buffers if type(segment) is int else 0)
                return
            parity = builder.op('urem', segment, 2)
            builder.branch(builder.cmp('eq', parity, 0),
                           lambda: load_segment(segment, 0), lambda: load_segment(segment, 1))

        def segment_base(segment):
            if panel.buffers == 1:
                return panel.rhs_base
            if type(segment) is int:
                return panel.buffer_base(segment % 2)
            return builder.op('add', panel.rhs_base,
                              builder.op('mul', builder.op('urem', segment, 2), panel.buffer_rows))

        def output_tiles(first, rows, row_block):
            return tuple(dict(output_row=first, output_column=builder.op('add', column, n * isa.DIM),
                rows=rows, columns=columns,
                accumulator_row=group.accumulator_row(row_block, n, active_column_blocks=active))
                for n, columns in enumerate(widths))

        def spatial_group(first, counts):
            tiles = tuple((first if i == 0 else builder.op('add', first, i * isa.DIM), rows)
                          for i, rows in enumerate(counts))
            outputs = tuple(output_tiles(start, rows, i) for i, (start, rows) in enumerate(tiles))
            span = panel.reduction_tiles if mode == 'overlap' else seg
            prepared.epoch.require(max(2, span * active * len(counts)))
            if p.bias:
                for block in outputs:
                    for out in block:
                        lower('initialize_bias', out)
            load_any(0)
            complete('spatial_segment_preparation_ready', {})

            def compute_segment(segment):
                base = segment_base(segment)
                for (start, rows), block in zip(tiles, outputs):
                    def body(u, start=start, rows=rows, block=block):
                        r0 = _add(builder, _mul(builder, segment, seg), _mul(builder, u, unit))
                        tap = builder.op('udiv', r0, chunks)
                        chunk = builder.op('urem', r0, chunks)
                        ky = builder.op('udiv', tap, kw)
                        kx = builder.op('urem', tap, kw)
                        channel = builder.op('mul', chunk, isa.DIM)
                        if input_transfers is None:
                            input_fragments(start, rows, ky, kx, channel, isa.DIM,
                                            lambda f: lower('load_input', f))
                        else:
                            input_fragments(start, rows, ky, kx, channel, isa.DIM,
                                            lambda f: input_transfers.emit(builder, lower, f))
                        first_unit = _predicate_and(builder, builder.cmp('eq', segment, 0),
                                                    builder.cmp('eq', u, 0))
                        for t in range(unit):
                            slot = _add(builder, _mul(builder, u, unit), t)
                            initial = first_unit if t == 0 else False
                            for n, out in enumerate(block):
                                lower('compute', dict(out, lhs_row=lhs + t * isa.DIM,
                                    rhs_row=builder.op('add', base, builder.op('mul',
                                        _add(builder, _mul(builder, slot, active), n), isa.DIM)),
                                    depth=isa.DIM, first_reduction=initial, bias=p.bias,
                                    fresh_weights=True))
                    builder.loop(0, seg // unit, 1, body)

            last = panel.segments - 1
            if mode == 'overlap':
                # Prefetch the next segment into the other buffer, then consume
                # the current one. The selected local WAR completion law orders
                # each buffer refill after its previous readers.
                def step(segment):
                    load_any(builder.op('add', segment, 1))
                    compute_segment(segment)
                if last:
                    builder.loop(0, last, 1, step)
                compute_segment(last)
            else:
                compute_segment(0)

                def step(segment):
                    load_any(segment)
                    complete('spatial_segment_rhs_ready', {})
                    compute_segment(segment)
                if last:
                    builder.loop(1, panel.segments, 1, step)
            complete('spatial_group_reduction_epoch_complete', {})
            readout(tuple(out for block in outputs for out in block))
            complete('spatial_output_last_use', {})

        extent = group.row_blocks * isa.DIM
        full, tail = divmod(pixels, extent)
        if full:
            builder.loop(0, full, 1, lambda m: spatial_group(builder.op('mul', m, extent),
                                                             (isa.DIM,) * group.row_blocks))
        if tail:
            whole, rest = divmod(tail, isa.DIM)
            spatial_group(full * extent, (isa.DIM,) * whole + ((rest,) if rest else ()))

    full_columns, last_columns = divmod(p.output_channels, isa.DIM)
    phases, tail = divmod(full_columns, panel.column_blocks)
    if phases:
        builder.loop(0, phases, 1, lambda n: phase(
            builder.op('mul', n, panel.column_blocks * isa.DIM), (isa.DIM,) * panel.column_blocks))
    widths = (isa.DIM,) * tail + ((last_columns,) if last_columns else ())
    if widths:
        phase(phases * panel.column_blocks * isa.DIM, widths)
    return dict(mechanism='k_segmented_spatial_convolution_panels', source_sha256=prepared.source.identity,
        original_output_hw=[oh, ow], m_rows=isa.DIM, spatial_tiles=(pixels + isa.DIM - 1) // isa.DIM,
        original_row_tiles=batch * oh * ((ow + isa.DIM - 1) // isa.DIM),
        rhs_rows=panel.rhs_rows, rhs_base=panel.rhs_base, n_phase_tiles=panel.column_blocks,
        accumulator_rows=panel.accumulator_rows * group.row_blocks,
        segment_tiles=seg, segments=panel.segments, rhs_buffers=panel.buffers, k_segment_mode=mode,
        reduction_order=['kernel_y', 'kernel_x', 'input_channel'],
        gather='shared padded-coordinate row/image fragments per K segment; disjoint zero/valid/zero DMA bands',
        completion=('initializer+first segment preparation; '
                    + ('every later segment preparation; ' if mode == 'drain' else '')
                    + 'complete K/N group epoch; common readout; output last use'),
        compute_epoch=asdict(prepared.epoch),
        max_actual_compute_pairs_per_epoch=(panel.reduction_tiles if mode == 'overlap' else seg)
            * panel.column_blocks * group.row_blocks,
        max_input_transfers_per_k=isa.DIM,
        physical_mapping_verified=False, target_execution=False, timing=None)
