"""Assemble the PyTorch, frontend, native host and frozen-device evidence by original ID."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def collect(args):
    roster_path = args.campaign / "joint_final_coverage/coverage.json"
    fingerprint = hashlib.sha256(roster_path.read_bytes()).hexdigest()
    if (
        fingerprint
        != "74465b1ebd799719eb8c05b1a28cda36fb678e4e6e9971d3e1db9c935df11009"
    ):
        raise ValueError("unexpected campaign roster")
    roster = {
        (group, case): row
        for group, group_data in load(roster_path)["groups"].items()
        for case, row in group_data["obligations"].items()
    }
    rows = {}

    def add(
        group,
        case,
        source,
        reference,
        outputs,
        passed,
        exact,
        frontend,
        host,
        artifacts,
    ):
        key = group, case
        if key not in roster or key in rows:
            raise ValueError(f"unknown or duplicate obligation {key}")
        rel = Path(group, case)
        target = args.out / rel
        target.mkdir(parents=True, exist_ok=True)
        save(target / "replay.json", source)
        save(target / "historical.json", roster[key])
        for filename, path in artifacts.items():
            shutil.copyfile(path, target / filename)
        rows[key] = {
            "group": group,
            "case": case,
            "original": roster[key]["status"],
            "pytorch": "pass" if passed else "fail",
            "exact": exact,
            "outputs": len(outputs),
            "elements": sum(v["elements"] for v in outputs),
            "model2mlir": frontend,
            "original_prepared": (
                (
                    "exact"
                    if all(v["exact_values"] for v in source["prepared_outputs"])
                    else "mismatch"
                )
                if "prepared_outputs" in source
                else "unexamined"
            ),
            "native_host": host,
            "frozen_spike": "not_run",
            "frozen_refusal": "pass" if source.get("frozen_compiler_refusal") else "",
            "reference": reference,
            "receipt": str(rel / "replay.json"),
        }

    for r in load(args.core / "rows.json"):
        name = r["historical_obligation"]
        folder = args.core / name
        outputs = list(r["checks"]["export"].values())
        frontend = r["frontend"]
        artifacts = {"aten.py": folder / "aten.txt"}
        if frontend:
            artifacts["forward.mlir"] = folder / "forward.mlir"
        if r.get("frozen_compiler_refusal"):
            artifacts["refusal.json"] = folder / "refusal.json"
        add(
            "core",
            name,
            r,
            r["scope"],
            outputs,
            r["pytorch_status"] == "passed",
            all(v["max_abs_error"] == 0 for v in outputs),
            "verified" if frontend and not frontend["opaque_calls"] else "unchecked",
            "pass" if "native_host" in r["checks"] else "not_run",
            artifacts,
        )

    for r in load(args.fused / "results.json"):
        name = r["case"]
        folder = args.fused / name
        outputs = list(r["exported"].values())
        add(
            "core",
            name,
            r,
            r["oracle"],
            outputs,
            True,
            all(v["max_abs_error"] == 0 for v in outputs),
            "verified"
            if r["verified_mlir"] and not r["opaque_calls"]
            else "incomplete",
            "pass" if "native_host" in r else "not_run",
            {"aten.py": folder / "forward.py", "forward.mlir": folder / "forward.mlir"},
        )

    for r in load(args.scale / "report.json")["cases"]:
        name = r["case"]
        outputs = r["outputs"]
        artifacts = {"aten.py": args.scale / f"{name}.torch.txt"}
        frontend = r.get("frontend", {}).get("status", "unchecked")
        if (args.scale / f"{name}.mlir").is_file():
            artifacts["forward.mlir"] = args.scale / f"{name}.mlir"
        add(
            r["group"],
            name,
            r,
            r["reference"],
            outputs,
            r["status"] == "exact",
            all(v["mismatches"] == 0 for v in outputs),
            frontend,
            "not_run",
            artifacts,
        )

    for r in load(args.models / "rows.json"):
        name = r["historical_obligation"]
        group = r["group"]
        add(
            group,
            name,
            r,
            r["scope"],
            r["outputs"],
            r["pytorch_status"] == "pass",
            all(v["exact_values"] for v in r["outputs"]),
            "archived_capture",
            "not_run",
            {},
        )
        # The archived traces include large parameter manifests. Link to their verified source.
        directory = (
            Path(r["capture"])
            if group == "models"
            else args.campaign / "private_corpus_input/public" / name
        )
        link = args.out / group / name / "frontend-trace.json"
        trace = (directory / "frontend-trace.json").resolve(strict=True)
        if not link.exists():
            link.symlink_to(os.path.relpath(trace, link.parent))
        if link.resolve(strict=True) != trace:
            raise ValueError(f"unexpected trace link for {name}")

    if rows.keys() != roster.keys():
        raise ValueError(
            f"missing or excess roster entries: {rows.keys() ^ roster.keys()}"
        )
    for r in load(args.spike / "rows.json"):
        name = r["case"]
        row = rows["core", name]
        if row["frozen_spike"] != "not_run":
            raise ValueError(f"duplicate device result {name}")
        row["frozen_spike"] = (
            "exact"
            if all(v["max_abs_error"] == 0 for v in r["outputs"].values())
            else "within_bound"
        )
        save(args.out / "core" / name / "spike.json", r)
    ordered = [rows[key] for key in roster]
    save(args.out / "rows.json", ordered)
    with (args.out / "coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ordered[0])
        writer.writeheader()
        writer.writerows(ordered)
    summary = {
        k: dict(Counter(str(row[k]) for row in ordered))
        for k in (
            "group",
            "original",
            "pytorch",
            "exact",
            "model2mlir",
            "original_prepared",
            "native_host",
            "frozen_spike",
        )
    }
    summary.update(
        roster_sha256=fingerprint,
        cases=len(ordered),
        logical_output_tensors=sum(r["outputs"] for r in ordered),
        logical_output_elements=sum(r["elements"] for r in ordered),
    )
    save(args.out / "summary.json", summary)
    lines = [
        "# Gemmini final campaign reconstruction",
        "",
        f"The pinned October roster has {len(ordered)} obligations. The tables link each original obligation to its reference, PyTorch result, and fresh device evidence where available.",
        "",
        "[Summary](summary.json) · [CSV](coverage.csv) · [Machine-readable rows](rows.json)",
        "",
        "The native-host column records execution of newly converted MLIR. The Spike column records a fresh execution of an archived Gemmini executable. Each full-model row covers one captured phase invocation. Dataset quality, session trajectories and accelerator timing require separate measurements.",
        "",
    ]
    mismatches = [r for r in ordered if r["original_prepared"] == "mismatch"]
    if mismatches:
        lines.extend(["## Archived graph differences", ""])
        for row in mismatches:
            lines.append(
                f"The original quantized and prepared graphs differ for [{row['case']}]({row['receipt']}). The receipt records both comparisons against the frozen outputs."
            )
        lines.append("")
    for group in load(roster_path)["groups"]:
        lines.extend(
            [
                f"## {group.capitalize()}",
                "",
                "| Obligation | October grade | PyTorch | Outputs | model2MLIR | Native host | Frozen Spike |",
                "| --- | --- | --- | ---: | --- | --- | --- |",
            ]
        )
        for row in ordered:
            if row["group"] != group:
                continue
            name = row["case"]
            directory = Path(group, name)
            label = (
                "exact"
                if row["exact"]
                else ("within policy" if row["pytorch"] == "pass" else "mismatch")
            )
            device = row["frozen_spike"]
            if device != "not_run":
                device = f"[{device}]({directory}/spike.json)"
            elif row["frozen_refusal"]:
                device = f"[compiler refusal]({directory}/refusal.json)"
            frontend = row["model2mlir"]
            if (args.out / directory / "forward.mlir").is_file():
                frontend = f"[{frontend}]({directory}/forward.mlir)"
            elif frontend == "archived_capture":
                frontend = f"[archived ATen]({directory}/frontend-trace.json)"
            lines.append(
                f"| [{name}]({row['receipt']}) | [{row['original']}]({directory}/historical.json) | {label} | {row['outputs']} | {frontend} | {row['native_host']} | {device} |"
            )
        lines.append("")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign", "core", "fused", "scale", "models", "spike", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    summary = collect(cli.parse_args())
    print(json.dumps(summary, indent=2))
    raise SystemExit(int(summary["pytorch"].get("fail", 0) > 0))
