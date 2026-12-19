"""Compile and time an original shared-RHS graph across the scratchpad boundary.

Run with the installed Merlin and the pinned Gemmini runtime tools:
PYTHONPATH=. python tests/integration/shared_panels.py --design PATH --out PATH
"""

import argparse
import json
from pathlib import Path

import numpy as np

from conversion.input_to_matrix.mixed import compile_mixed, supports_region
from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading.phase import harness
from merlin.runtime.abi import signature
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools


def graph(m, k, n):
    lhs, rhs, out = f"tensor<{m}x{k}xi8>", f"tensor<{k}x{n}xi8>", f"tensor<{m}x{n}xi32>"

    def product(i, left):
        return f"""
    %empty{i} = tensor.empty() : {out}
    %zero{i} = arith.constant 0 : i32
    %fill{i} = linalg.fill ins(%zero{i} : i32) outs(%empty{i} : {out}) -> {out}
    %p{i} = linalg.generic {{
      indexing_maps = [affine_map<(m,n,k)->(m,k)>, affine_map<(m,n,k)->(k,n)>, affine_map<(m,n,k)->(m,n)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    }} ins(%{left}, %w : {lhs}, {rhs}) outs(%fill{i} : {out}) {{
      ^bb0(%x{i}: i8, %weight{i}: i8, %s{i}: i32):
        %wide_x{i} = arith.extsi %x{i} : i8 to i32
        %wide_w{i} = arith.extsi %weight{i} : i8 to i32
        %v{i} = arith.muli %wide_x{i}, %wide_w{i} : i32
        %sum{i} = arith.addi %s{i}, %v{i} : i32
        linalg.yield %sum{i} : i32
    }} -> {out}
"""

    return f"""module {{
  func.func @forward(%a: {lhs}, %b: {lhs}, %w: {rhs}) -> ({out}, {out}) {{
    {product(0, "a")}
    {product(1, "b")}
    return %p0, %p1 : {out}, {out}
  }}
}}
"""


def run(design_path, destination, engine, timeout, facts=None, *, row_join=False):
    if row_join and facts is None:
        raise ValueError("row join requires target-qualified RTL facts")
    design_path = design_path.resolve()
    design = load_design(design_path)
    mapping = design.software["mappings"]["matmul"]
    dim = mapping["tile"][0]
    m, k = 1, 8 * dim - 1
    lhs_rows = ((k + dim - 1) // dim) * dim
    bound = ((design.memory(mapping["operand_storage"])["rows"] - lhs_rows) // lhs_rows) * dim
    tools = Tools.find()
    output = {}
    for n in (bound - 1, bound, bound + 1):
        case = destination / f"n-{n}"
        case.mkdir(parents=True)
        source = graph(m, k, n)
        (case / "original.mlir").write_text(source)
        prepared = FrontendProgram.from_prepared_ir("forward", source)
        plan = {"schema": "merlin.plan", "placement": {"shared_operands": True}}
        placed = lower_prepared(prepared, [design], plan, supports_region=supports_region, outlined=True, structured=True)
        path = case / "placed.mlir"
        path.write_text(placed.text)
        write_pretty_json(case / "placement.json", placed.placement)
        rng = np.random.default_rng(19)
        inputs = [rng.integers(-64, 64, (m, k), dtype=np.int8) for _ in range(2)]
        inputs.append(rng.integers(-64, 64, (k, n), dtype=np.int8))
        a, b, weights = [arg.astype(np.int32) for arg in inputs]
        expected = [a @ weights, b @ weights]
        harness_sources = harness(case, signature(source), inputs, expected, exact_float=True, warmup=True)
        arms = {}
        modes = {"stream": "shared_rhs", "panels": "shared_rhs_panels"}
        if facts is not None:
            modes["epochs"] = "shared_rhs_panels"
        if row_join:
            modes["row-joined"] = "shared_rhs_row_join"
        for arm, expected_route in modes.items():
            native = case / arm
            mixed = compile_mixed(path, design_path, native, shared_rhs="panels" if arm == "epochs" else arm,
                                  facts=facts if arm in ("epochs", "row-joined") else None)
            routes = [row["path"] for row in mixed["dispatches"]]
            assert routes == [expected_route], routes
            if arm != "stream":
                command_artifact = json.loads((native / mixed["command_scf_lowering"]).read_text())
                dispatch, = command_artifact["dispatches"]
                assert dispatch["routine"] == mixed["dispatches"][0]["symbol"]
                assert (native / dispatch["ir"]["path"]).is_file()
                assert (native / dispatch["plan"]["path"]).is_file()
                assert command_artifact["emission_artifacts"]["device_source"]["path"] == "dispatches.c"
            if arm == "epochs":
                phase = mixed["dispatches"][0]["panel_schedule"]
                assert all(part["proof"]["epoch_mode"] == "pure_phase_batches" for part in phase["parts"])
            elf = native / "forward.elf"
            if error := tools.link([*harness_sources, native / mixed["artifact"]], elf, host=True):
                raise RuntimeError(error)
            replay = replay_elf(elf, design.name, (engine,), native / "run", tools=tools, timeout_s=timeout)
            verdict = replay["runs"][0]
            if not verdict["passed"]:
                raise RuntimeError(verdict)
            arms[arm] = verdict
        if engine == "spike-timing":
            assert all(
                row["engine_build"]["pinned"] and row["profile"]["timing_complete"]
                and row["profile"]["target_commands"]["compute_ws"] > 0 for row in arms.values()
            )
            stream = arms["stream"]["profile"]["target_commands"]
            panels = arms["panels"]["profile"]["target_commands"]
            assert panels["load"] < stream["load"] and panels["store"] == stream["store"]
            if "epochs" in arms:
                epochs = arms["epochs"]["profile"]["target_commands"]
                assert epochs["load"] == panels["load"] and epochs["fence"] < panels["fence"]
            if row_join:
                joined = arms["row-joined"]["profile"]["target_commands"]
                assert joined["compute_ws"] * 2 == stream["compute_ws"]
                assert joined["store"] == stream["store"]
        output[str(n)] = arms
    receipt = {"boundary_n": bound, "k": k, "engine": engine, "cases": output}
    write_pretty_json(destination / "comparison.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", default="spike-timing")
    parser.add_argument("--facts", type=Path, help="include an arm using target-qualified ordered epochs")
    parser.add_argument("--row-join", action="store_true", help="include the checked joined-row specialization")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    run(args.design, args.out, args.engine, args.timeout, args.facts, row_join=args.row_join)
