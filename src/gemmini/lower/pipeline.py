"""Semantic dispatch from the logical program into shared target schedules."""

from __future__ import annotations

from math import prod
from gemmini.patterns.frontend import infer_tensors, parse_source
from gemmini.emit.context import EmissionContext
from gemmini.machine.isa import PACKAGE_ROOT


def compile_buffer(buffer, *, symbol="kernel_entry", target_output=None):
    cb = infer_tensors(buffer)
    for command in cb["commands"]:
        if "requant" in command.get("attributes", {}).get("epilogue", []):
            # The selected readout supports f32 scale with half-even rounding;
            # the declared integer shift stage has a different numeric contract.
            declined = {
                **cb,
                "commands": [],
                "declined": {
                    "op": "requant",
                    "reason": "selected target has no exact integer-shift requant readout or contraction-scoped route",
                },
            }
            return declined, '"builtin.module"() ({}) : () -> ()\n'
    if cb.get("params", {}).get("frontend_entry_bindings") is not None:
        from gemmini.patterns.frontend import prepare_direct_program_abi

        cb = prepare_direct_program_abi(cb)
    elif not cb.get("kernel_abi"):
        from gemmini.patterns.frontend import declare_logical_pointer_abi

        cb = declare_logical_pointer_abi(cb)
    ctx = EmissionContext(cb, symbol)
    if cb.get("params", {}).get("address_space_boundary"):
        from gemmini.machine.commands import flush

        ctx.fence()
        ctx.emit(flush())
    residents, products = {}, {}
    from pathlib import Path
    from merlin.compiler.selection.knobs import knob

    shared = knob(
        "SHARED_PRODUCTS", default="off", values=("off", "on", "single_panel", "equal_partitions"), root=PACKAGE_ROOT
    )
    groups, consumed = {}, set()
    from gemmini.lower.products.resident_rhs import resident_groups

    resident_epochs = resident_groups(cb)
    rhs_reuse = knob("RHS_PRODUCTS", default="off", values=("off", "on", "capacity"), root=PACKAGE_ROOT)
    rhs_groups = {}
    if rhs_reuse in ("on", "capacity"):
        from gemmini.lower.products.resident_rhs import rhs_product_groups

        rhs_groups = rhs_product_groups(cb)
    if shared != "off":
        from gemmini.lower.products.siblings import sibling_groups

        groups = {rows[0]["command_index"]: rows for rows in sibling_groups(cb)}
    for command_index, command in enumerate(cb["commands"]):
        if command_index in consumed:
            continue
        op = command["opcode"]
        a = command.get("operands", {})
        attrs = command.get("attributes", {})
        ctx.current_source_index = attrs.get("merlin.source_op_index")
        if op == "RES_PACK":
            residents[a["dst"]] = residents.get(a["src"], a["src"])
        elif op == "EVICT":
            pass  # Each schedule owns its physical operand lifetimes.
        elif op in ("MATMUL", "MATMUL_RESIDENT"):
            products[a["dst"]] = (a["lhs"], residents.get(a["rhs"], a["rhs"]), attrs)
        elif op == "COMMIT":
            if command_index in resident_epochs and not any(
                row["command_index"] in consumed for row in resident_epochs[command_index]
            ):
                from gemmini.lower.products.resident_rhs import lower_resident_products

                receipt = lower_resident_products(ctx, resident_epochs[command_index])
                if receipt:
                    consumed.update(row["command_index"] for row in resident_epochs[command_index])
                    ctx.metadata.setdefault("resident_rhs", []).append(receipt)
                    continue
            if command_index in rhs_groups and not any(
                row["command_index"] in consumed for row in rhs_groups[command_index]
            ):
                from gemmini.lower.products.resident_rhs import lower_resident_products

                receipt = lower_resident_products(ctx, rhs_groups[command_index], ordinary=True)
                if receipt:
                    consumed.update(row["command_index"] for row in rhs_groups[command_index])
                    ctx.metadata.setdefault("rhs_products", []).append(receipt)
                    continue
            if command_index in groups and not any(row["command_index"] in consumed for row in groups[command_index]):
                from gemmini.lower.products.siblings import lower_shared_products

                receipt = lower_shared_products(
                    ctx,
                    groups[command_index],
                    single_panel_only=shared == "single_panel",
                    equal_operand_partitions=shared == "equal_partitions",
                )
                if receipt:
                    consumed.update(row["command_index"] for row in groups[command_index])
                    ctx.metadata.setdefault("shared_products", []).append(receipt)
                    continue
            if a["src"] not in products:
                raise ValueError(f"commit reads unlowered accumulator {a['src']}")
            lhs, rhs, product_attrs = products[a["src"]]
            from gemmini.lower.dense.base import lower_dense

            ash, bsh = ctx.spec(lhs)["shape"], ctx.spec(rhs)["shape"]
            combined = {**product_attrs, **attrs}
            dest, producer_attrs = _pool_target(ctx, a["dst"], [ash[-2], bsh[-1]], combined)
            lower_dense(ctx, lhs, rhs, dest, m=ash[-2], k=ash[-1], n=bsh[-1], attributes=producer_attrs)
            if dest != a["dst"]:
                from gemmini.lower.fused.pooling import lower_pool

                lower_pool(ctx, dest, a["dst"], combined)
        elif op == "CONV2D":
            from gemmini.lower.convolution.base import lower_conv

            fused_pool = knob("CONV_POOL_FUSION", default="off", values=("off", "on"), root=PACKAGE_ROOT)
            if fused_pool == "on" and "maxpool" in attrs.get("epilogue", []):
                from gemmini.lower.fused.convolution_pool import lower_conv_pool

                if lower_conv_pool(ctx, a["ifm"], residents.get(a["weight"], a["weight"]), a["dst"], attrs):
                    continue
            shape = ctx.spec(a["ifm"])["shape"]
            dest, producer_attrs = _pool_target(
                ctx, a["dst"], [shape[0] * prod(attrs.get("pool_in_dims", [1, 1])), attrs["kernel"][-1]], attrs
            )
            rhs = residents.get(a["weight"], a["weight"])
            spatial = knob(
                "CONV_SPATIAL_PANELS",
                default="off",
                values=("off", "on", "full_channels", "full_spatial"),
                root=PACKAGE_ROOT,
            )
            # Complete-call comparisons favor flattened rows for 3x3 kernels
            # with at least one full input-channel tile. Short reductions and
            # large windows keep their separately tested incumbent schedules.
            from gemmini.machine.isa import DIM

            spatial_family = tuple(producer_attrs["kernel"][:2]) == (3, 3) and producer_attrs["kernel"][2] >= DIM
            if spatial == "on" or spatial in ("full_channels", "full_spatial") and spatial_family:
                from gemmini.lower.convolution.spatial_panels import lower as lower_spatial_panels

                if lower_spatial_panels(ctx, a["ifm"], rhs, dest, producer_attrs, allow_wide=spatial == "full_spatial"):
                    if dest != a["dst"]:
                        from gemmini.lower.fused.pooling import lower_pool

                        lower_pool(ctx, dest, a["dst"], attrs)
                    continue
            channel_phases = knob("CONV_CHANNEL_PHASES", default="off", values=("off", "on"), root=PACKAGE_ROOT)
            if channel_phases == "on":
                from gemmini.lower.convolution.channel_phases import lower as lower_channel_phases

                if lower_channel_phases(ctx, a["ifm"], rhs, dest, producer_attrs):
                    if dest != a["dst"]:
                        from gemmini.lower.fused.pooling import lower_pool

                        lower_pool(ctx, dest, a["dst"], attrs)
                    continue
            horizontal = knob("CONV_HORIZONTAL_REDUCTION", default="off", values=("off", "on"), root=PACKAGE_ROOT)
            if horizontal == "on":
                from gemmini.lower.convolution.flattened_rows import (
                    can_lower as can_lower_horizontal,
                    lower as lower_horizontal,
                )

                if can_lower_horizontal(ctx, a["ifm"], rhs, dest, producer_attrs):
                    receipt = lower_horizontal(ctx, a["ifm"], rhs, dest, producer_attrs)
                    if receipt:
                        ctx.metadata.setdefault("horizontal_convolution", []).append(receipt)
                        if dest != a["dst"]:
                            from gemmini.lower.fused.pooling import lower_pool

                            lower_pool(ctx, dest, a["dst"], attrs)
                        continue
            pointwise = knob("POINTWISE_DENSE", default="off", values=("off", "on"), root=PACKAGE_ROOT)
            strided_pointwise = knob("POINTWISE_STRIDED_DENSE", default="off", values=("off", "on"), root=PACKAGE_ROOT)
            if strided_pointwise == "on":
                from gemmini.lower.fused.pointwise import can_lower_strided_pointwise, lower_strided_pointwise

                if can_lower_strided_pointwise(ctx, a["ifm"], rhs, dest, producer_attrs):
                    lower_strided_pointwise(ctx, a["ifm"], rhs, dest, producer_attrs)
                    if dest != a["dst"]:
                        from gemmini.lower.fused.pooling import lower_pool

                        lower_pool(ctx, dest, a["dst"], attrs)
                    continue
            if pointwise == "on":
                from gemmini.lower.fused.pointwise import can_lower_pointwise, lower_pointwise

                if can_lower_pointwise(ctx, a["ifm"], rhs, dest, producer_attrs):
                    lower_pointwise(ctx, a["ifm"], rhs, dest, producer_attrs)
                else:
                    lower_conv(ctx, a["ifm"], rhs, dest, producer_attrs)
            else:
                lower_conv(ctx, a["ifm"], rhs, dest, producer_attrs)
            if dest != a["dst"]:
                from gemmini.lower.fused.pooling import lower_pool

                lower_pool(ctx, dest, a["dst"], attrs)
        elif op == "MOVEMENT":
            from gemmini.lower.movement.elementwise import lower_movement

            lower_movement(ctx, a, attrs)
        elif op == "ACCUMULATOR_READOUT":
            from gemmini.lower.movement.elementwise import lower_readout

            lower_readout(ctx, a, attrs)
        elif op == "STRIDED_MOVEMENT":
            from gemmini.lower.movement.transpose import lower_transpose

            lower_transpose(ctx, a, attrs)
        elif op == "STRIDED_SLICE":
            from gemmini.lower.movement.slice import lower_slice

            lower_slice(ctx, a, attrs)
        elif op == "INTEGER_CONCAT":
            from gemmini.lower.movement.concat import lower_concat

            lower_concat(ctx, a, attrs)
        elif op == "INTEGER_INSERT_SLICE":
            from gemmini.lower.movement.pad import lower_pad

            lower_pad(ctx, a, attrs)
        elif op == "COMPOSED_INTEGER_SLICE":
            from gemmini.lower.movement.composition import lower_composed_slice

            lower_composed_slice(ctx, a, attrs)
        elif op == "RESIDUAL_ADD":
            from gemmini.lower.movement.elementwise import lower_residual

            lower_residual(ctx, a, attrs)
        elif op == "MAXPOOL2D":
            from gemmini.lower.fused.pooling import lower_pool

            lower_pool(ctx, a["src"], a["dst"], attrs)
        elif op == "BIAS_ADD":
            from gemmini.lower.movement.elementwise import lower_bias

            lower_bias(ctx, a, attrs)
        elif op in ("ATTENTION_QK", "ATTENTION_PV"):
            from gemmini.lower.fused.attention import lower_qk, lower_pv

            (lower_qk if op == "ATTENTION_QK" else lower_pv)(ctx, a, attrs)
        elif op == "BATCHED_MATMUL":
            from gemmini.lower.products.head_batches import lower_head_batches

            lower_head_batches(ctx, a, attrs)
        else:
            raise ValueError(f"target lowering not implemented for {op}")
    artifact = ctx.finish()
    if target_output is not None:
        Path(target_output).write_text(ctx.target_text, encoding="utf-8")
    if ctx.metadata:
        cb.setdefault("params", {})["compiler_lowering"] = ctx.metadata
    # These are the source/logical operations actually consumed by this
    # emitter. Residency declarations are storage effects, not extra compute
    # regions. Report static placement without inventing host time or traffic.
    families = {
        "COMMIT": "contraction",
        "CONV2D": "conv2d",
        "ATTENTION_QK": "contraction",
        "ATTENTION_PV": "contraction",
        "BATCHED_MATMUL": "contraction",
        "MOVEMENT": "movement",
        "STRIDED_MOVEMENT": "movement",
        "STRIDED_SLICE": "movement",
        "INTEGER_CONCAT": "movement",
        "INTEGER_INSERT_SLICE": "movement",
        "COMPOSED_INTEGER_SLICE": "movement",
        "MAXPOOL2D": "pool",
        "BIAS_ADD": "elementwise",
        "RESIDUAL_ADD": "elementwise",
        "ACCUMULATOR_READOUT": "readout",
    }
    placement = []
    for index, command in enumerate(cb["commands"]):
        if command["opcode"] not in families:
            continue
        attrs = command.get("attributes", {})
        placement.append(
            {
                "lane": "gemmini",
                "family": attrs.get("prov.family", families[command["opcode"]]),
                "command_index": index,
                "device_form": command["opcode"],
                "source_op_index": attrs.get("merlin.source_op_index"),
                "source_region_id": attrs.get("prov.region_id"),
                "reason": "typed logical operation consumed by target schedule emission",
                "epilogue": list(attrs.get("epilogue", [])),
            }
        )
    cb.setdefault("params", {})["lane_placement"] = placement
    if cb.get("params", {}).get("frontend_entry_bindings") is not None:
        from gemmini.patterns.frontend import build_direct_program_plan

        cb = (
            build_direct_program_plan(
                cb["params"].get("frontend_source", ""), cb, schedule_instruction_count=len(ctx.emitted)
            )
            if cb["params"].get("frontend_source")
            else cb
        )
    return cb, artifact


def compile_source(text, *, symbol="kernel_entry", target_output=None):
    return compile_buffer(parse_source(text), symbol=symbol, target_output=target_output)


def _pool_target(ctx, dst, shape, attributes):
    if "maxpool" not in attributes.get("epilogue", []):
        return dst, attributes
    if ctx.spec(dst)["dtype"] != "i8":
        raise ValueError("selected device pooling requires narrowed i8 readout")
    name = "_unpooled_" + dst + "_" + str(len(ctx.tensors))
    ctx.alloc(name, shape, "i8")
    attrs = dict(attributes)
    attrs["epilogue"] = [e for e in attributes["epilogue"] if e != "maxpool"]
    return name, attrs
