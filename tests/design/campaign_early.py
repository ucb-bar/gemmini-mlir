"""Reconstruct the shared 159-core capsule suite of the October 26 campaigns in PyTorch."""

import argparse
import csv
import json
import runpy
from collections import Counter
from pathlib import Path

import torch
from campaign_core import STIMULUS_SHA, digest, fixture_hashes, replay
from campaign_models import screen

ROSTERS = (
    "a1ec0721d56adef58e1d558d4be1459abb2798de82f472defd8ea710ac9933cc",
    "63153c355e49ded5df2383b503fe8ccb2bf568faa93133c3621a6dcfb91f3bfb",
)
FIXTURES = "b17c41372e3dd427f76da3cf5d66299e1d3fa65ed8367c31d46f0ff986428630"


def pinned_cohort(root, roster_sha):
    coverage = (root / "joint_final_coverage/coverage.json").read_bytes()
    if digest(coverage) != roster_sha:
        raise ValueError("unexpected October 26 campaign")
    roster = json.loads(coverage)["groups"]["core"]["obligations"]
    manifest = {
        n: fixture_hashes(root / "private_corpus_input/public" / n) for n in roster
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if digest(raw) != FIXTURES or len(roster) != 159:
        raise ValueError("earlier core corpus has changed")
    return roster


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("fresh4", "fresh5", "framework", "backend-python", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    first = pinned_cohort(args.fresh4, ROSTERS[0])
    second = pinned_cohort(args.fresh5, ROSTERS[1])
    if set(first) != set(second):
        raise ValueError("October 26 core rosters differ")
    stimulus = args.framework / "src/merlin/common/stimulus.py"
    if digest(stimulus.read_bytes()) != STIMULUS_SHA:
        raise ValueError("unexpected stimulus implementation")
    fill = runpy.run_path(str(stimulus))["fill"]
    from campaign_early_calibration import replay_case

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cpu.get_cpu_capability() != "DEFAULT":
        raise RuntimeError("use the original ATEN_CPU_CAPABILITY=default")
    rows = []
    lines = [
        "# October 26 Gemmini core capsules",
        "",
        "The fresh4 and fresh5 core rosters contain the same 159 IDs. The runner verifies both rosters and their shared capsule fingerprints. Each comparison uses the earlier fixtures. The historical grades come from the two separate final reports.",
        "",
        "[Coverage CSV](coverage.csv) · [Summary](summary.json)",
        "",
        "| Capsule | PyTorch | Outputs | Reference | fresh4 grade | fresh5 grade |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for name in second:
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        if name.startswith("P"):
            record = replay_case(
                args.fresh4.resolve(), args.fresh5.resolve(), name, out
            )
            evidence = list(record["exported"].values())
            source = record["oracle"]
            exact = all(v["max_abs_error"] == 0 for v in evidence)
        elif name.startswith(("SY_source_", "SY_micro_model")):
            screens = []
            for root in (args.fresh4, args.fresh5):
                corpus = root / "private_corpus_input"
                with torch.inference_mode():
                    screens.append(
                        screen(corpus / "public" / name, corpus / "policy/3" / name)
                    )
            if (
                screens[0]["bindings"] != screens[1]["bindings"]
                or screens[0]["outputs"] != screens[1]["outputs"]
            ):
                raise ValueError(f"October 26 screen inputs or outputs differ: {name}")
            record = screens[1]
            evidence = record["outputs"]
            source = record["scope"]
            exact = all(v["exact_values"] for v in evidence)
        else:
            record = replay(
                args.fresh5.resolve() / "private_corpus_input/public" / name,
                out,
                fill,
                args.backend_python.absolute(),
                args.fresh5.resolve() / "joint_frozen_submission/gemmini-opt",
                refusal_reason="no declared readout or contraction-scoped route for half-up integer requant",
                mlir=True,
            )
            evidence = list(record["checks"]["export"].values())
            source = record["scope"]
            exact = all(v["max_abs_error"] == 0 for v in evidence)
        record["historical_core_obligation"] = {
            "fresh4": first[name],
            "fresh5": second[name],
        }
        (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        row = {
            "case": name,
            "exact": exact,
            "outputs": len(evidence),
            "elements": sum(v["elements"] for v in evidence),
            "reference": source,
            "fresh4": first[name]["status"],
            "fresh5": second[name]["status"],
            "receipt": f"{name}/result.json",
        }
        rows.append(row)
        lines.append(
            f"| [{name}]({row['receipt']}) | {'exact' if exact else 'mismatch'} | {len(evidence)} | {source} | {row['fresh4']} | {row['fresh5']} |"
        )
    (args.out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (args.out / "coverage.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        "cases": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "outputs": sum(r["outputs"] for r in rows),
        "elements": sum(r["elements"] for r in rows),
        "fresh4_grades": dict(Counter(r["fresh4"] for r in rows)),
        "fresh5_grades": dict(Counter(r["fresh5"] for r in rows)),
        "roster_sha256": list(ROSTERS),
        "logical_fixture_sha256": FIXTURES,
    }
    (args.out / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(counts))
    if counts["exact"] != 159:
        raise AssertionError(
            "October 26 corpus did not reproduce 159 exact numerical results"
        )


if __name__ == "__main__":
    main()
