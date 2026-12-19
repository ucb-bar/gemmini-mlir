"""Lower exact independent projections by retaining each RHS tile across products."""

import math

from merlin.compiler import interface
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


def check_gain(value):
    if not math.isfinite(value) or abs(value) * 2**31 > float.fromhex("0x1.fffffep127"):
        raise ValueError("the scaled Gemmini readout requires a finite binary32 product")
    return value


def _legacy_products(dispatch):
    block = dispatch.regions[0].block
    steps = list(block.ops)
    products, commits = steps[:-1:2], steps[1:-1:2]
    if len(products) < 2 or len(products) != len(commits):
        raise ValueError("shared projection requires at least two products and their commits")
    if len(products[0].operands) != 2 or len(products[0].operands[0].type.get_shape()) != 2:
        raise ValueError("shared projection requires rank-two products with no bias")
    if tuple(steps[-1].operands) != tuple(c.results[0] for c in commits):
        raise ValueError("shared projection requires all committed results in order")
    rhs = products[0].operands[1]
    left = []
    scale = commits[0].attributes.get("scale")
    epilogue = commits[0].attributes["epilogue"]
    for product, commit in zip(products, commits, strict=True):
        if (interface.op_name(product) != interface.MATMUL or len(product.operands) != 2
                or product.operands[1] is not rhs or interface.op_name(commit) != interface.COMMIT
                or tuple(commit.operands) != tuple(product.results) or commit.attributes.get("scale") != scale
                or commit.attributes["epilogue"] != epilogue):
            raise ValueError("shared projections need the same RHS and exact readout")
        left.append(product.operands[0])
    if [value.data for value in epilogue] not in ([], ["scale"], ["relu", "scale"]):
        raise ValueError("shared projection does not support this epilogue")
    return left, rhs, scale.value.data if scale is not None else None, len(epilogue) == 2


def _structured_products(dispatch, placed=None):
    from merlin.compiler.interface import structured

    block = placed.block if placed is not None else dispatch.regions[0].block
    products = placed.projections() if placed is not None else structured.projections(dispatch)
    first = products[0]
    if any(product.scale != first.scale or product.relu != first.relu for product in products):
        raise ValueError("shared projections need the same exact readout")
    left = [block.args[product.operands[0]] for product in products]
    return left, block.args[first.operands[1]], first.scale, first.relu


def lower(dispatch, design, symbol, *, placed=None, panel_receipt=None, command_program=None, facts=None, row_join=False):
    block = placed.block if placed is not None else dispatch.regions[0].block
    if placed is not None or "body" in dispatch.attributes:
        left, rhs, scale, relu = _structured_products(dispatch, placed)
    else:
        left, rhs, scale, relu = _legacy_products(dispatch)
    if len(left[0].type.get_shape()) != 2:
        raise ValueError("shared projection requires rank-two products")
    m, k = left[0].type.get_shape()
    _, n = rhs.type.get_shape()
    count = len(left)
    attrs = placed.attributes if placed is not None else dispatch.attributes
    mapping = attrs["mapping"].data
    spec = design.software["mappings"][mapping]
    bindings = design.software["readout_bindings"][mapping]
    dim = spec["tile"][0]
    programming = design.software["programming"]
    if (programming["hazard_policy"] != "hardware_reservation_station"
            or programming["issue_order"] != "dependency_ready_per_queue"):
        raise ValueError("shared projection requires ordered Gemmini reservation-station hazards")
    if ("rhs" not in spec["retained_inputs"] or spec["tile"] != [dim] * 3 or spec["transpose_weights"]
            or any(lhs.type != left[0].type for lhs in left) or not bounded_signed_dot(design, mapping, k)):
        raise ValueError("the shared RHS schedule requires equal, bounded untransposed products")
    if count * dim > design.memory(spec["result_storage"])["rows"]:
        raise ValueError("shared projection exceeds accumulator capacity")
    scaled = scale is not None
    activation = "NO_ACTIVATION"
    if scaled:
        gain = check_gain(scale)
        if "scaled" not in bindings:
            raise ValueError("shared projection requires the spec's scaled readout")
        if relu:
            if gain < 0 or "relu_after_narrow" not in bindings["scaled"]:
                raise ValueError("shared projection ReLU cannot commute with this readout")
            activation = "RELU"
    else:
        gain = 1.0
    output = "elem_t" if scaled else "acc_t"
    names = [f"a{i}" for i in range(count)]
    outs = [f"c{i}" for i in range(count)]
    if set(block.args) != {*left, rhs}:
        raise ValueError("shared projections require only external product operands")
    inputs_by_index = dict(zip(left, names, strict=True)) | {rhs: "weight"}
    args = [*(f"const elem_t *{inputs_by_index[arg]}" for arg in block.args),
            *(f"{output} *{name}" for name in outs)]
    arguments = list(dispatch.operands)
    if not scaled and not relu and panel_receipt is not None and placed is not None:
        from conversion.input_to_matrix.shared_panels import lower as lower_panels
        from merlin.compiler.ir.certificates import ir_digest

        # Try the explicitly selected checked specialization before streaming.
        result = lower_panels(design, mapping, symbol, args, names, outs, m=m, k=k, n=n,
                              source_identity=ir_digest(placed.function), facts=facts,
                              row_join=placed if row_join else None)
        if result is not None:
            (text, kernel, module), receipt = result
            panel_receipt.update(receipt)
            if command_program is not None:
                external = {arg: index for index, arg in enumerate(block.args)}
                ports = (external[rhs], *(external[arg] for arg in left),
                         *range(len(external), len(external) + count))
                command_program.update(kernel=kernel, module=module, ports=ports)
            return arguments, text
    return arguments, SOURCE.format(symbol=symbol, args=", ".join(args), dim=dim, count=count, m=m, k=k, n=n,
                                    inputs=", ".join(inputs_by_index[arg] for arg in left),
                                    outputs=", ".join(outs), output=output,
                                    activation=activation, gain=gain.hex(), full=int(not scaled))


SOURCE = """#include "include/gemmini.h"
_Static_assert(DIM == {dim} && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");
void {symbol}({args}) {{
    enum {{ M = {m}, K = {k}, N = {n}, COUNT = {count} }};
    const elem_t *a[COUNT] = {{{inputs}}};
    {output} *c[COUNT] = {{{outputs}}};
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_config_ld(K);
    gemmini_extended3_config_ld(N, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended_config_st(N * sizeof({output}), {activation}, {gain}f);
    for (int i = 0; i < M; i += DIM) {{
        int rows = M - i < DIM ? M - i : DIM;
        for (int j = 0; j < N; j += DIM) {{
            int cols = N - j < DIM ? N - j : DIM;
            for (int k = 0; k < K; k += DIM) {{
                int depth = K - k < DIM ? K - k : DIM;
                gemmini_extended_mvin2(weight + (long)k * N + j, DIM, cols, depth);
                for (int p = 0; p < COUNT; ++p) {{
                    unsigned acc = (1u << 31) | ((unsigned)(k != 0) << 30) | p * DIM;
                    gemmini_extended_mvin(a[p] + (long)i * K + k, 0, depth, rows);
                    gemmini_extended_preload(DIM, acc, cols, depth, cols, rows);
                    gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, depth, rows, DIM, DIM);
                }}
            }}
            for (int p = 0; p < COUNT; ++p) {{
                unsigned acc = (1u << 31) | ({full}u << 29) | p * DIM;
                gemmini_extended_mvout(c[p] + (long)i * N + j, acc, cols, rows);
            }}
        }}
    }}
    gemmini_fence();
}}
"""
