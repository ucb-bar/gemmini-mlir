"""Exercise automatic two-window selection through the maintained Gemmini compiler."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from conversion.input_to_matrix.mixed import compile_mixed, supports_region
from compiler.backend import isa
from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.schedule.blocks import Compute, Load, Preload, Store
from merlin.compiler.schedule.kernel_ir.ir import evaluate, instances
from merlin.compiler.schedule.kernel_ir.parse import parse_kernel
from merlin.compiler.schedule.nests.counted import decode_dense_call
from merlin.compiler.target.systolic.panels.pipeline import DRAIN
from merlin.contracts import load_design
from merlin.oot.engines import Outcome
from merlin.oot.engines.drivers.annotated_spike import OBJDUMP, counter_window
from merlin.oot.grading.dispatch_trace import replay as replay_commands
from merlin.oot.grading.phase import harness
from merlin.oot.grading.probe import matmul_program
from merlin.runtime.abi import signature
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools


def check_commands(elf, replay, dispatch, plan, tools, design_path):
    """Check the executed command word, host pointer, local rows and full fences in order."""
    disassembly = subprocess.run([tools.bin / OBJDUMP, "-d", "--no-show-raw-insn", elf],
                                 capture_output=True, check=True, text=True).stdout
    digest = replay["elf_sha256"]
    outcome = Outcome(elf.stem, "dense_panels", {}, False, elf=str(elf), sha256=digest)
    scope = counter_window(disassembly) | {"elf_sha256": digest}
    _, bases, captured = replay_commands(
        outcome, scope, [{"symbol": dispatch["symbol"], "inputs": [0, 1], "outputs": [0]}],
        tools, "gemmini", design_path.parent, timeout=120, ordered=True,
    )[0]
    kernel = parse_kernel(plan.read_text())
    pointers = dict(zip((arg.name for arg in kernel.args), bases, strict=True))
    _, k, n = dispatch["shape_mkn"]
    expected = [None, isa.flush(0), isa.config_ex(), isa.config_ld(k), isa.config_ld(n, channel=1),
                isa.config_st(n * 4), None]
    for call, indices in instances(kernel):
        if call.instr == DRAIN:
            expected.append(None)
            continue
        logical = tuple((name, evaluate(value, indices)) for name, value in call.args if name != "host")
        operation = decode_dense_call(replace(call, args=logical))
        if isinstance(operation, (Load, Store)):
            pointer = dict(call.args)["host"]
            host = pointers[pointer.tensor] + evaluate(pointer.offset, indices)
        if isinstance(operation, Load):
            expected.append(isa.mvin(host, operation.row, operation.rows, operation.cols,
                                     channel=int(operation.role != "lhs")))
        elif isinstance(operation, Store):
            expected.append(isa.mvout(host, isa.acc_addr(operation.accumulator_row, full=True),
                                      operation.rows, operation.cols))
        elif isinstance(operation, Preload):
            dest = isa.acc_addr(operation.accumulator_row, accumulate=operation.accumulate)
            expected.append(isa.preload(operation.weight_row, dest, operation.weight_rows, operation.cols,
                                        operation.rows, operation.cols))
        elif isinstance(operation, Compute):
            expected.append(isa.compute_preloaded(operation.input_row, a_rows=operation.rows, a_cols=operation.cols))
        else:
            raise ValueError(f"unexpected dense panel command {call.instr}")
    expected.append(None)  # Return fence in the backend's SCF-to-C wrapper.
    observed = [None if word is None else (word >> 25, rs1, rs2) for _, word, rs1, rs2 in captured]
    assert observed == expected
    artifact = elf.parent / "executed-commands.json"
    write_pretty_json(artifact, {"scope": scope, "expected": expected, "executed": observed, "exact_match": True})
    return artifact


def compare(design_path, facts, destination, engines):
    design = load_design(design_path)
    tools = Tools.find()
    rng = np.random.default_rng(762)
    report = {}
    for shape in ((47, 45, 35), (32, 16, 48)):
        m, k, n = shape
        case = destination / "x".join(map(str, shape))
        case.mkdir(parents=True, exist_ok=False)
        original = matmul_program(*shape)
        prepared = FrontendProgram.from_prepared_ir("forward", original)
        placed = lower_prepared(prepared, [design], {"schema": "merlin.plan"}, supports_region=supports_region,
                                 outlined=True, structured=True)
        source = case / "placed.mlir"
        source.write_text(placed.text)
        lhs = rng.integers(-128, 128, (m, k), dtype=np.int8)
        rhs = rng.integers(-128, 128, (k, n), dtype=np.int8)
        captures = harness(case, signature(original), [lhs, rhs], [lhs.astype(np.int32) @ rhs.astype(np.int32)])
        variants = {}
        for variant in ("default", "automatic"):
            native = case / variant
            plan = None
            compiled = compile_mixed(source, design_path, native, facts=facts, dense_panels=variant == "automatic")
            dispatch, = compiled["dispatches"]
            if variant == "automatic" and k > design.software["mappings"]["matmul"]["tile"][1]:
                assert dispatch["path"] == "matmul_two_window"
                selected = dispatch["dense_panels"]["schedule"]["automatic_panels"]
                assert selected["selected"] == "two_window" and selected["proof_attempts"] <= 8
                artifacts = json.loads((native / compiled["command_scf_lowering"]).read_text())
                receipt, = artifacts["dispatches"]
                assert receipt["routine"] == dispatch["symbol"]
                assert all((native / receipt[key]["path"]).is_file() for key in ("plan", "ir"))
                plan = native / receipt["plan"]["path"]
            else:
                assert dispatch["path"] == "matmul" and "command_scf_lowering" not in compiled
                if variant == "automatic":
                    assert "single reduction panel" in dispatch["schedule_fallback"]["reason"]
                    assert (native / "dispatches.c").read_bytes() == (case / "default/dispatches.c").read_bytes()
            elf = native / "forward.elf"
            if error := tools.link([*captures, native / compiled["artifact"]], elf, host=True):
                raise RuntimeError(error)
            replay = replay_elf(elf, design.name, engines, native / "run",
                                design=design_path.parent, tools=tools, timeout_s=120)
            assert all(row["passed"] for row in replay["runs"]), replay
            for row in replay["runs"]:
                if row["timed_cycles"] is not None:
                    assert row["engine_build"]["state"] == "match" and row["timed_cycles"] > 0
            command_trace = check_commands(elf, replay, dispatch, plan, tools, design_path) if plan else None
            variants[variant] = {
                "compile": (native / "mixed.json").relative_to(destination).as_posix(),
                "replay": (native / "run/elf-replay.json").relative_to(destination).as_posix(),
                "command_trace": command_trace.relative_to(destination).as_posix() if command_trace else None,
                "measurements": {row["engine"]: row["timed_cycles"] for row in replay["runs"]},
            }

        no_facts = case / "missing-facts"
        fallback = compile_mixed(source, design_path, no_facts, dense_panels=True)
        dispatch, = fallback["dispatches"]
        assert "pinned RTL facts" in dispatch["schedule_fallback"]["reason"]
        assert (no_facts / "dispatches.c").read_bytes() == (case / "default/dispatches.c").read_bytes()
        variants["missing_facts"] = (no_facts / "mixed.json").relative_to(destination).as_posix()
        if k > design.software["mappings"]["matmul"]["tile"][1]:
            changed_facts = case / "changed-facts.json"
            changed_facts.write_bytes(facts.read_bytes() + b"\n")
            changed = case / "changed-facts"
            fallback = compile_mixed(source, design_path, changed, facts=changed_facts, dense_panels=True)
            dispatch, = fallback["dispatches"]
            assert "differ from the selected ordering receipt" in dispatch["schedule_fallback"]["reason"]
            assert (changed / "dispatches.c").read_bytes() == (case / "default/dispatches.c").read_bytes()
            variants["changed_facts"] = (changed / "mixed.json").relative_to(destination).as_posix()
        report[case.name] = variants
    write_pretty_json(destination / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engines", nargs="+", default=("spike", "spike-timing"))
    args = parser.parse_args()
    compare(args.design.resolve(), args.facts, args.out, args.engines)
