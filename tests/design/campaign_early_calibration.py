"""Replay calibration members of the fresh4 and fresh5 October 159-case core rosters.

Usage: python campaign_early_calibration.py FRESH4 FRESH5 OUT
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import torch
import yaml
from campaign_fused import (
    FusedCapsule,
    archived_outputs,
    compare,
    digest,
    original_inputs,
)

ROSTER = Path("joint_final_coverage/coverage.json")
SCORES = Path("joint_final_coverage/core/runs/gemmini-capsule-bench")
FIXTURES = Path("private_corpus_input/public")
FRESH4_SHA = "a1ec0721d56adef58e1d558d4be1459abb2798de82f472defd8ea710ac9933cc"
FRESH5_SHA = "63153c355e49ded5df2383b503fe8ccb2bf568faa93133c3621a6dcfb91f3bfb"


@lru_cache(maxsize=2)
def cohort(run, expected):
    raw = (run / ROSTER).read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"unexpected historical roster: {run}")
    return json.loads(raw)["groups"]["core"]["obligations"]


def evidence(run, name):
    directory = run / SCORES / name
    build = directory / "generated"
    score = json.loads((directory / "capsule_result.json").read_bytes())
    tier = score["tiers"]["L2"]
    if (
        tier["status"] != "pass"
        or tier["engine"] != "spike"
        or not tier["measured_now"]
    ):
        raise ValueError(f"missing independent measured Spike output for {run}/{name}")
    console_path = build / "oracle_console.log"
    raw = console_path.read_bytes()
    metric, frames = raw.split(b"\n", 1)
    if not re.fullmatch(rb"METRIC cycles \d+", metric) or not frames.startswith(
        b"OUT_B64_BEGIN "
    ):
        raise ValueError(f"unexpected console layout: {console_path}")
    build_record = build / "readback_build.json"
    provenance = [build_record, console_path, directory / "capsule_result.json"]
    return {
        "sources": {
            str(p.relative_to(run)): digest(p.read_bytes()) for p in provenance
        },
        "recorded_harness_sha256": json.loads(build_record.read_bytes())[
            "harness_sha256"
        ],
        "full_output_stream_sha256": digest(frames),
        "historical_score": score["status"],
        "historical_spike": tier["status"],
    }


def replay_case(fresh4, fresh5, name, out):
    from m2m import convert

    first = cohort(fresh4, FRESH4_SHA)
    second = cohort(fresh5, FRESH5_SHA)
    if not name.startswith(("P", "CH_")) or name not in first or name not in second:
        raise ValueError(f"case outside both archived calibration rosters: {name}")
    fixture = FIXTURES / name
    folder = fresh5 / fixture
    previous = fresh4 / fixture
    hashes = {}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            h = digest(path.read_bytes())
            if digest((previous / path.name).read_bytes()) != h:
                raise ValueError(f"fixture differs between runs: {fixture / path.name}")
            hashes[path.name] = h
    proofs = [evidence(run, name) for run in (fresh4, fresh5)]
    for field in ("recorded_harness_sha256", "full_output_stream_sha256"):
        if proofs[0][field] != proofs[1][field]:
            raise ValueError(f"fresh4 and fresh5 {field} differ: {name}")

    build = fresh5 / SCORES / name / "generated"
    command = json.loads((build / "command_buffer.json").read_bytes())
    pointer_abi = command["compiler_pointer_abi"]
    if pointer_abi["version"] != 1:
        raise ValueError("unknown recorded pointer ABI")
    # The early compiler wrote the machine entry's pointer order separately.
    args = [{"tensor": n} for n in pointer_abi["arguments"]]
    if (
        "kernel_abi" in command
        and [x["tensor"] for x in command["kernel_abi"]["args"]]
        != pointer_abi["arguments"]
    ):
        raise ValueError("logical and machine ABI disagree")
    command["kernel_abi"] = {"args": args}
    spec = yaml.safe_load((folder / "capsule.yaml").read_bytes())
    inputs = original_inputs(build, spec, command)
    model = FusedCapsule(spec).eval()
    oracle, expected, sources = archived_outputs(folder, build, fresh5, fresh5)
    with torch.no_grad():
        eager = compare(model(*inputs), expected, command)
        exported = convert(model, inputs)
        exported.module.verify()
        if exported.opaque_calls:
            raise ValueError(f"opaque calls: {exported.opaque_calls}")
        traced = compare(exported.exported_program.module()(*inputs), expected, command)
    out.mkdir(parents=True, exist_ok=True)
    (out / "forward.mlir").write_text(exported.mlir_text)
    (out / "forward.py").write_text(exported.exported_program.graph_module.code)
    sources.extend((build / "command_buffer.json", build / "harness.c"))
    record = {
        "case": name,
        "group": "core",
        "historical_obligation": name,
        "operation": model.op,
        "pytorch_status": "passed",
        "oracle": oracle,
        "numeric_policy": spec["numeric_policy"],
        "shared_fixture_sha256": hashes,
        "inputs_sha256": {
            k: digest(t.numpy().tobytes())
            for k, t in zip(model.operands, inputs, strict=True)
        },
        "source_sha256": {
            str(p.relative_to(fresh5)): digest(p.read_bytes()) for p in sources
        },
        "eager": eager,
        "exported": traced,
        "verified_mlir": True,
        "opaque_calls": [],
        "mlir_sha256": digest(exported.mlir_text.encode()),
        "fresh4": {
            "source_run": str(fresh4),
            "final_status": first[name]["status"],
            **proofs[0],
        },
        "fresh5": {
            "source_run": str(fresh5),
            "final_status": second[name]["status"],
            **proofs[1],
        },
    }
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def replay_cohort(earlier, later, out):
    first = cohort(earlier, FRESH4_SHA)
    second = cohort(later, FRESH5_SHA)
    if first.keys() != second.keys() or len(first) != 159:
        raise ValueError("fresh4 and fresh5 core membership differs")
    records = []
    for name in sorted(n for n in second if n.startswith(("P", "CH_"))):
        record = replay_case(earlier, later, name, out / name)
        records.append(record)
        print(f"{name}: {len(record['eager'])} matching outputs", flush=True)
    (out / "results.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fresh4", type=Path)
    cli.add_argument("fresh5", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    replay_cohort(args.fresh4, args.fresh5, args.out)


if __name__ == "__main__":
    main()
