"""Exercise automatic two-window selection through the maintained Gemmini compiler."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from conversion.input_to_matrix.mixed import compile_mixed, supports_region
from compiler.backend import isa
from merlin.common.digest import canonical_sha256, is_sha256, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined, timing_policy
from merlin.compiler.placement.experiment import TrialUnavailable, compare_choices
from merlin.compiler.schedule.blocks import Compute, Load, Preload, Store
from merlin.compiler.schedule.kernel_ir.ir import evaluate, instances
from merlin.compiler.schedule.kernel_ir.parse import parse_kernel
from merlin.compiler.schedule.nests.counted import decode_dense_call
from merlin.compiler.target.systolic.panels.pipeline import DRAIN
from merlin.contracts import load_design
from merlin.oot.engines import Outcome, select
from merlin.oot.engines.drivers.annotated_spike import EVIDENCE, OBJDUMP, REPORT, SCOPE, counter_window
from merlin.oot.grading.dispatch_trace import replay as replay_commands
from merlin.oot.grading.measurement import WARM_PROTOCOL, counter_scope
from merlin.oot.repository.command_scf import FILENAME as SCF_RECEIPT
from merlin.oot.grading.phase import harness
from merlin.oot.grading.probe import matmul_program
from merlin.runtime.abi import signature
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools


def check_commands(elf, replay, dispatch, plan, tools, design_path, *, out=None):
    """Check emitted command words and fences against a panel plan or the ordinary stream."""
    disassembly = subprocess.run([tools.bin / OBJDUMP, "-d", "--no-show-raw-insn", elf],
                                 capture_output=True, check=True, text=True).stdout
    digest = replay["elf_sha256"]
    outcome = Outcome(elf.stem, "dense_panels", {}, False, elf=str(elf), sha256=digest)
    scope = counter_window(disassembly) | {"elf_sha256": digest}
    _, bases, captured = replay_commands(
        outcome, scope, [{"symbol": dispatch["symbol"], "inputs": [0, 1], "outputs": [0]}],
        tools, "gemmini", design_path.parent, timeout=120, ordered=True,
    )[0]
    m, k, n = dispatch["shape_mkn"]
    expected = (stream_commands(bases, m, k, n) if plan is None
                else panel_commands(parse_kernel(plan.read_text()), bases, k, n))
    observed = [None if word is None else (word >> 25, rs1, rs2) for _, word, rs1, rs2 in captured]
    assert observed == expected
    artifact = (elf.parent if out is None else out) / "executed-commands.json"
    write_pretty_json(artifact, {"scope": scope, "expected": expected, "executed": observed, "exact_match": True})
    return artifact


def stream_commands(bases, m, k, n):
    """Reference data addresses and order for the maintained stream_tiles control."""
    lhs, rhs, out = bases
    dim = isa.DIM
    expected = [isa.flush(), isa.config_ex(), isa.config_st(n * 4), isa.config_ld(k), isa.config_ld(n, channel=1)]
    for row in range(0, m, dim):
        rows = min(dim, m - row)
        for col in range(0, n, dim):
            cols = min(dim, n - col)
            for depth in range(0, k, dim):
                panel = min(dim, k - depth)
                expected.extend((
                    isa.mvin(lhs + row * k + depth, 0, rows, panel),
                    isa.mvin(rhs + depth * n + col, dim, panel, cols, channel=1),
                    isa.preload(dim, isa.acc_addr(0, accumulate=depth > 0), panel, cols, rows, cols),
                    isa.compute_preloaded(0, a_rows=rows, a_cols=panel),
                ))
            expected.append(isa.mvout(out + (row * n + col) * 4, isa.acc_addr(0, full=True), rows, cols))
    expected.append(None)
    return expected


def panel_commands(kernel, bases, k, n):
    """Use the independent ISA packer to check actual counted panel operands."""
    pointers = dict(zip((arg.name for arg in kernel.args), bases, strict=True))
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
    return expected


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


def qualify_policy(design_path, facts, destination):
    """Train on two source extents, then compile and check a sealed intermediate extent."""
    from conversion.input_to_matrix import dense_panel_policy, dense_panels

    design = load_design(design_path)
    tools = Tools.find()
    platform = dense_panels.select_platform(design, facts)
    identity = dense_panel_policy.identity(design, platform, tools)
    baseline, candidate = dense_panel_policy.BASELINE, dense_panel_policy.CANDIDATE
    target = design_path.parent
    engines = {name: select(design.name, engine=name, tools=tools, design=target).engine_build
               for name in ("spike", "spike-timing")}
    if any(row["state"] != "match" or not row["pinned"] for row in engines.values()):
        raise ValueError("dense panel timing requires pinned functional and cycle-approximate engines")
    destination.mkdir(parents=True, exist_ok=False)
    selection = {"class": "raw_dense_panels", "sites": [0], "baseline": baseline,
                 "options": {baseline: [baseline], candidate: [candidate]}, "complete_for_candidates": True}
    tile_m, tile_k, tile_n = design.software["mappings"]["matmul"]["tile"]
    k, n = 3 * tile_k - 3, 2 * tile_n + 3
    first_m, last_m = 2 * tile_m + 1, 3 * tile_m - 1
    heldout_m = (first_m + last_m) // 2

    def trial(name, shape, split, *, policy=None):
        out = destination / name
        out.mkdir()
        m, k, n = shape
        original = matmul_program(*shape)
        prepared = FrontendProgram.from_prepared_ir("forward", original)
        placed = lower_prepared(prepared, [design], {"schema": "merlin.plan"}, supports_region=supports_region,
                                outlined=True, structured=True)
        source = out / "placed.mlir"
        source.write_text(placed.text)
        program = ir.parse(placed.text)
        dispatch, = outlined.dispatches(program)
        assert dense_panel_policy.whole_entry(program, dispatch)
        profile = dense_panel_policy.profile(dispatch, dense_panels.read_problem(dispatch, design))

        rng = np.random.default_rng([3301 if split == "train" else 21701, m, k, n])
        lhs = rng.integers(-128, 128, (m, k), dtype=np.int8)
        rhs = rng.integers(-128, 128, (k, n), dtype=np.int8)
        host = harness(out, signature(original), [lhs, rhs], [lhs.astype(np.int32) @ rhs.astype(np.int32)],
                       warmup=True)
        arms = {}
        counters = dict.fromkeys((baseline, candidate), 0)
        scope_sha256 = None
        host_sha256 = None
        for strategy in (baseline, candidate):
            directory = out / strategy
            automatic = strategy == candidate
            compiled = compile_mixed(source, design_path, directory, facts=facts,
                                     dense_panels=automatic and policy is None,
                                     dense_panel_policy=policy if automatic else None)
            row, = compiled["dispatches"]
            assert row["path"] == ("matmul_two_window" if automatic else "matmul")
            if policy is not None and automatic:
                assert row["dense_panel_policy"]["preferred"]
            assert compiled["input_sha256"] == sha256_file(source) and compiled["design_sha256"] == design.sha256
            assert compiled["artifact_sha256"] == sha256_file(directory / compiled["artifact"])
            proof = directory / compiled["program_schedule_lowering"]
            proof_hash = sha256_file(proof)
            program_proof = json.loads(proof.read_text())
            assert program_proof["device_object_sha256"] == sha256_file(directory / "dispatches.o")
            previous_host = host_sha256
            host_sha256 = program_proof["host_graph_sha256"]
            assert previous_host is None or previous_host == host_sha256
            plan = None
            if automatic:
                command, = json.loads((directory / SCF_RECEIPT).read_text())["dispatches"]
                plan = directory / command["plan"]["path"]
                assert sha256_file(plan) == command["plan"]["sha256"] and command["routine"] == row["symbol"]
            elf = directory / "forward.elf"
            if error := tools.link([*host, directory / compiled["artifact"]], elf, host=True):
                raise RuntimeError(error)
            arms[strategy] = {"directory": directory, "elf": elf, "elf_sha256": sha256_file(elf),
                              "dispatch": row, "plan": plan, "proof_sha256": proof_hash}
        assert arms[baseline]["elf_sha256"] != arms[candidate]["elf_sha256"]

        def measure(options):
            nonlocal scope_sha256
            name, = options
            arm = arms[name]
            counters[name] += 1
            sample = arm["directory"] / f"sample-{counters[name]:02d}"
            replay = replay_elf(arm["elf"], design.name, engines, sample, sha256=arm["elf_sha256"],
                                design=target, tools=tools, timeout_s=120)
            if any(not row["passed"] or row["engine_build"] != engines[row["engine"]] for row in replay["runs"]):
                raise TrialUnavailable("the candidate failed correctness or the pinned runner changed")
            timing_dir = sample / "spike-timing"
            timing = timing_dir / REPORT
            report = json.loads(timing.read_text())
            cycles = replay["runs"][1]["timed_cycles"]
            scope = counter_scope(report)
            if (type(cycles) is not int or cycles <= 0 or report.get("estimated_cycles") != cycles
                    or report.get("timing_complete") is not True or report.get("execution_completed") is not True
                    or report.get("functional_status") != "PASS"
                    or report.get("elf_sha256") != arm["elf_sha256"] or scope.get("elf_sha256") != arm["elf_sha256"]
                    or report.get("model_sha256") != engines["spike-timing"]["sha256"]["model"]
                    or not is_sha256(scope.get("scope_sha256")) or report.get("scope_sha256") != scope["scope_sha256"]
                    or scope != json.loads((timing_dir / SCOPE).read_text())
                    or scope.get("evidence_sha256") != sha256_file(timing_dir / EVIDENCE)):
                raise TrialUnavailable("missing a complete ELF-bound timing window")
            scope_sha256 = scope_sha256 or scope["scope_sha256"]
            if scope_sha256 != scope["scope_sha256"]:
                raise TrialUnavailable("the paired timing scope changed")
            trace = check_commands(arm["elf"], replay, arm["dispatch"], arm["plan"], tools, design_path, out=sample)
            files = {path.relative_to(out).as_posix(): sha256_file(path) for path in (
                sample / "elf-replay.json", timing_dir / SCOPE, timing_dir / EVIDENCE, timing, trace,
            )}
            return {"cycles": cycles, "elf_sha256": arm["elf_sha256"], "timing_sha256": sha256_file(timing),
                    "program_schedule_lowering_sha256": arm["proof_sha256"],
                    "commands": {"exact_match": True, "sha256": sha256_file(trace),
                                 "artifact": trace.relative_to(out).as_posix()},
                    "replay": (sample / "elf-replay.json").relative_to(out).as_posix(),
                    "timing": timing.relative_to(out).as_posix(), "files": files}

        winner, trials = compare_choices([selection], [baseline], measure, budget=1, repeats=2)
        chosen, = winner
        result = {"identity": identity, "capture": sha256_file(out / "capture.bin"), "split": split,
                  "runner": canonical_sha256([engines, WARM_PROTOCOL, scope_sha256]),
                  "profile": profile, "baseline": baseline, "selected": chosen, "trials": trials,
                  "scope_sha256": scope_sha256, "engines": engines, "protocol": WARM_PROTOCOL,
                  "sample_protocol": {"fresh_process_per_sample": True, "untimed_warmups_per_process": 1,
                                      "measured_forward_calls_per_process": 1, "capture_tensors_shared_by_pair": True},
                  "frozen_policy_sha256": dense_panel_policy.policy_digest(policy) if policy is not None else None,
                  "placed_source_sha256": sha256_file(source), "host_graph_sha256": host_sha256,
                  "files": {path.relative_to(out).as_posix(): sha256_file(path) for path in (
                      source, out / "capture.bin", *(arm["elf"] for arm in arms.values()),
                      *(arm["directory"] / "program-schedule-lowering.json" for arm in arms.values()),
                  )}}
        write_pretty_json(out / "timing-evidence.json", result)
        return result, source

    training_names = [f"train-{m}" for m in (first_m, last_m)]
    train = [trial(name, (m, k, n), "train")[0] for name, m in zip(training_names, (first_m, last_m), strict=True)]
    policy = timing_policy.freeze(identity, train)
    policy_path = destination / "frozen-panel-policy.json"
    write_pretty_json(policy_path, policy)
    assert len(policy["rules"]) == 1, train
    policy_sha256 = dense_panel_policy.policy_digest(policy)
    policy_file_sha256 = sha256_file(policy_path)
    heldout_name = f"heldout-{heldout_m}"
    heldout, heldout_source = trial(heldout_name, (heldout_m, k, n), "heldout", policy=policy)
    assert heldout["capture"] not in {row["capture"] for row in train}
    assert heldout["runner"] == policy["runner"] and heldout["selected"] == candidate
    assert heldout["frozen_policy_sha256"] == policy_sha256 and sha256_file(policy_path) == policy_file_sha256
    compile_receipt = destination / heldout_name / candidate / "mixed.json"
    heldout_compile = json.loads(compile_receipt.read_text())
    assert heldout_compile["dense_panel_policy"]["sha256"] == policy_sha256
    assert heldout_compile["input_sha256"] == heldout["placed_source_sha256"]
    for comparison in (*heldout["trials"]["comparisons"], *heldout["trials"]["confirmations"]):
        samples = comparison["samples"]
        assert all(overlap["cycles"] < normal["cycles"]
                   for normal, overlap in zip(samples["baseline"], samples["candidate"], strict=True))

    outside = trial_source(destination / "outside.placed.mlir", design, (heldout_m, k + 1, n))
    below = trial_source(destination / "below.placed.mlir", design, (first_m - 2, k, n))
    changed_facts = destination / "changed-facts.json"
    changed_facts.write_bytes(facts.read_bytes() + b"\n")
    stale_policy = policy | {"identity": identity | {"library_sha256": "0" * 64}}
    fallbacks = []
    for name, source, selected_facts, selected_policy, expected in (
        ("outside-domain", outside, facts, policy, "no confirmed timing preference"),
        ("below-domain", below, facts, policy, "no confirmed timing preference"),
        ("missing-facts", heldout_source, None, policy, "pinned RTL facts"),
        ("changed-facts", heldout_source, changed_facts, policy, "differ from the selected ordering receipt"),
        ("stale-compiler", heldout_source, facts, stale_policy, "different platform, compiler or toolchain"),
    ):
        native = destination / name
        decision = compile_mixed(source, design_path, native, facts=selected_facts, dense_panel_policy=selected_policy)
        row, = decision["dispatches"]
        assert row["path"] == "matmul" and expected in row["schedule_fallback"]["reason"]
        if source == heldout_source:
            assert (native / "dispatches.c").read_bytes() == (
                destination / heldout_name / baseline / "dispatches.c"
            ).read_bytes()
        fallbacks.append(f"{name}/mixed.json")
    captures = [*training_names, heldout_name]
    training = [f"{name}/timing-evidence.json" for name in training_names]
    heldout_evidence = f"{heldout_name}/timing-evidence.json"
    files = [policy_path.name, *training, heldout_evidence, *fallbacks,
             compile_receipt.relative_to(destination).as_posix(), *(f"{name}/placed.mlir" for name in captures)]
    qualification = {"schema": "gemmini.dense_panel_qualification.v1", "frozen_policy": policy_path.name,
                     "canonical_policy_sha256": policy_sha256, "training": training, "heldout": heldout_evidence,
                     "heldout_compile": compile_receipt.relative_to(destination).as_posix(),
                     "fallbacks": fallbacks, "files": {name: sha256_file(destination / name) for name in files}}
    qualified = destination / "qualification.json"
    write_pretty_json(qualified, qualification)
    verify_policy(qualified)


def verify_policy(qualified):
    """Check the receipt's file bindings and reconstruct the frozen rule from its training records."""
    from conversion.input_to_matrix.dense_panel_policy import policy_digest

    def check_files(root, files):
        for name, expected in files.items():
            relative = Path(name)
            path = (root / relative).resolve(strict=True)
            if relative.is_absolute() or not path.is_relative_to(root) or sha256_file(path) != expected:
                raise ValueError(f"artifact differs from its saved qualification: {name}")

    qualified = Path(qualified).resolve(strict=True)
    root = qualified.parent
    receipt = json.loads(qualified.read_text())
    if receipt.get("schema") != "gemmini.dense_panel_qualification.v1":
        raise ValueError("expected a Gemmini dense panel qualification receipt")
    check_files(root, receipt["files"])
    members = [*receipt["training"], receipt["heldout"]]
    if not {*members, receipt["frozen_policy"], receipt["heldout_compile"], *receipt["fallbacks"]} <= receipt["files"].keys():
        raise ValueError("qualification does not pin every supplied policy and evidence file")
    policy = json.loads((root / receipt["frozen_policy"]).read_text())
    evidence = []
    for name in members:
        path = root / name
        row = json.loads(path.read_text())
        check_files(path.parent, row["files"])
        if row["capture"] != row["files"]["capture.bin"] or row["placed_source_sha256"] != row["files"]["placed.mlir"]:
            raise ValueError("qualification capture or source digest does not match its archived input")
        for trial in (*row["trials"]["comparisons"], *row["trials"]["confirmations"]):
            for samples in trial["samples"].values():
                for sample in samples:
                    check_files(path.parent, sample["files"])
                    if (sample["files"][sample["timing"]] != sample["timing_sha256"]
                            or sample["files"][sample["commands"]["artifact"]] != sample["commands"]["sha256"]):
                        raise ValueError("qualification timing or command digest does not match its saved replay")
        evidence.append(row)
    *train, heldout = evidence
    digest = policy_digest(policy)
    frozen = timing_policy.freeze(policy["identity"], train, margin=policy["margin"])
    compiled = json.loads((root / receipt["heldout_compile"]).read_text())
    if (canonical_sha256(frozen) != digest or receipt["canonical_policy_sha256"] != digest
            or heldout["split"] != "heldout" or heldout["frozen_policy_sha256"] != digest
            or heldout["identity"] != policy["identity"] or heldout["runner"] != policy["runner"]
            or compiled["dense_panel_policy"]["sha256"] != digest
            or compiled["input_sha256"] != heldout["placed_source_sha256"]
            or heldout["capture"] in {row["capture"] for row in train}):
        raise ValueError("training and held-out receipts do not bind the same frozen rule")


def trial_source(source, design, shape):
    prepared = FrontendProgram.from_prepared_ir("forward", matmul_program(*shape))
    placed = lower_prepared(prepared, [design], {"schema": "merlin.plan"}, supports_region=supports_region,
                            outlined=True, structured=True)
    source.write_text(placed.text)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--facts", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engines", nargs="+", default=("spike", "spike-timing"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--qualify-policy", action="store_true", help="freeze measured training and replay a held-out source")
    mode.add_argument("--verify-policy", type=Path, help="verify a saved qualification and its archived evidence")
    args = parser.parse_args()
    if args.verify_policy is not None:
        verify_policy(args.verify_policy)
        print(f"verified {args.verify_policy}")
    elif not (args.design and args.facts and args.out):
        parser.error("replay requires --design, --facts and --out")
    elif args.qualify_policy:
        qualify_policy(args.design.resolve(), args.facts, args.out)
    else:
        compare(args.design.resolve(), args.facts, args.out, args.engines)
