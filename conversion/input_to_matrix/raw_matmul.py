"""Lower one complete prepared, signed-byte matrix product to primitive WS commands."""

from xdsl.dialects.builtin import TensorType

from merlin.compiler.frontend.ir import entry_function, parse
from merlin.compiler.global_opt import discover


def _unused_tensor_extension(op):
    if op.name != "linalg.generic" or len(op.results) != 1 or op.results[0].first_use:
        return False
    if not all(isinstance(v.type, TensorType) for v in op.operands):
        return False
    return [inst.name for inst in op.body.block.ops] in (
        ["arith.extsi", "linalg.yield"],
        ["arith.extui", "linalg.yield"],
    )


def lower(text, design):
    """Select the dispatch whose live result implements the entire function."""
    module = parse(text)
    module.verify()
    block = entry_function(module).body.block
    ops = list(block.ops)
    if block.last_op.name != "func.return" or len(block.last_op.operands) != 1:
        raise ValueError("requires a single returned matrix")
    result = block.last_op.operands[0]
    candidates = discover(design, text)["regions"]
    for region in candidates:
        if "retain" in region["parameters"]:
            continue
        members = [ops[i] for i in region["ops"]]
        dot = members[0]
        if result.owner is not members[-1] or tuple(dot.inputs) != tuple(
            block.args[:2]
        ):
            continue
        params = region["parameters"]
        with_bias = "bias_argument" in params
        if (
            len(block.args) != 2 + int(with_bias)
            or with_bias
            and params["bias_argument"] != 2
        ):
            continue
        if any(
            (op.name == "linalg.fill" and not op.results)
            or op not in members
            and not _unused_tensor_extension(op)
            and op.name
            not in {
                "func.return",
                "arith.constant",
                "tensor.empty",
                "tensor.splat",
                "linalg.fill",
            }
            for op in ops
        ):
            continue
        row = design.software["mappings"][region["mapping"]]
        if row["tile"] != [16, 16, 16] or row["transpose_weights"]:
            raise ValueError("unsupported matrix programming model")
        scaled = "scale" in params
        m, k = dot.inputs[0].type.get_shape()[-2:]
        _, n = dot.inputs[1].type.get_shape()[-2:]
        replacements = {
            "M_SIZE": m,
            "N_SIZE": n,
            "K_SIZE": k,
            "RESULT_T": "elem_t" if scaled else "acc_t",
            "BIAS_ARG": "const acc_t bias[N_SIZE], " if with_bias else "",
            "BIAS_INIT": (
                "gemmini_config_ld(0);\n"
                "            gemmini_extended_mvin(&bias[j], 1u << 31, cols, rows);"
            )
            if with_bias
            else "",
            "ACCUMULATE": "1" if with_bias else "(k != 0)",
            "READ_FULL": 0 if scaled else 1,
            "STORE_SCALE": float(params.get("scale", 1)).hex() + "f",
            "ACTIVATION": "RELU" if params.get("relu") else "NO_ACTIVATION",
        }
        source = SOURCE
        for key in (
            "BIAS_ARG",
            "BIAS_INIT",
            "ACCUMULATE",
            "READ_FULL",
            "STORE_SCALE",
            "ACTIVATION",
            "RESULT_T",
            "M_SIZE",
            "N_SIZE",
            "K_SIZE",
        ):
            source = source.replace("@" + key + "@", str(replacements[key]))
        source = source.replace("[N_SIZE]", f"[{n}]")
        if "batch" in params:
            count = params["batch"]
            if with_bias or scaled:
                raise ValueError("batched epilogues need a separate binding")
            source = source.replace("void run(", "static void run_plane(")
            source += f"""
void run(const elem_t a[{count}][{m}][{k}], const elem_t b[{count}][{k}][{n}],
         acc_t c[{count}][{m}][{n}]) {{
    for (int batch = 0; batch < {count}; ++batch) run_plane(a[batch], b[batch], c[batch]);
}}
"""
        return source
    raise ValueError("no complete supported dispatch for the given program")


SOURCE = """#include "include/gemmini.h"
_Static_assert(DIM == 16 && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");
void run(const elem_t a[@M_SIZE@][@K_SIZE@], const elem_t b[@K_SIZE@][@N_SIZE@], @BIAS_ARG@@RESULT_T@ c[@M_SIZE@][@N_SIZE@]) {
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_extended_config_st(@N_SIZE@ * sizeof(@RESULT_T@), @ACTIVATION@, @STORE_SCALE@);
    for (int i = 0; i < @M_SIZE@; i += DIM) {
        int rows = @M_SIZE@-i < DIM ? @M_SIZE@-i : DIM;
        for (int j = 0; j < @N_SIZE@; j += DIM) {
            int cols = @N_SIZE@-j < DIM ? @N_SIZE@-j : DIM;
            @BIAS_INIT@
            for (int k = 0; k < @K_SIZE@; k += DIM) {
                int depth = @K_SIZE@-k < DIM ? @K_SIZE@-k : DIM;
                gemmini_config_ld(@K_SIZE@);
                gemmini_extended_mvin(&a[i][k], 0, depth, rows);
                gemmini_config_ld(@N_SIZE@);
                gemmini_extended_mvin(&b[k][j], DIM, cols, depth);
                uint32_t dst = (1u << 31) | ((uint32_t)@ACCUMULATE@ << 30);
                gemmini_extended_preload(DIM, dst, cols, depth, cols, rows);
                gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, depth, rows, DIM, DIM);
            }
            gemmini_extended_mvout(&c[i][j], (1u << 31) | ((uint32_t)@READ_FULL@ << 29), cols, rows);
        }
    }
    gemmini_fence();
}
"""


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from merlin.contracts import load_design

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = lower(args.program.read_text(), load_design(args.spec))
    with args.out.open("x") as destination:
        destination.write(source)
