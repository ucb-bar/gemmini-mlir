"""Replay the 40 scalability and three connected-program obligations of the frozen campaign.

Usage (with the October evaluator's src and packages/merlin-experiments/src on PYTHONPATH):
    python campaign_scale.py --campaign CAMPAIGN_DIRECTORY --out REPORT_DIRECTORY
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from campaign_scale_ops import CapsuleModule
from campaign_scale_programs import checked, digest, program_case

ROSTER_SHA = "74465b1ebd799719eb8c05b1a28cda36fb678e4e6e9971d3e1db9c935df11009"
SELECTION_SHA = "59be60bc863044660ae1266c699b1d240fcd93798781626319ab2b7ffd10176a"
DTYPES = {"i8": np.int8, "i32": np.int32, "i64": np.int64, "f32": np.float32}


def original_evaluator():
    from merlin.runtime import commandbuffer, tensor
    from merlin.targetgen import capsule_golden

    from merlin.common import stimulus

    for module, fingerprint in (
        (
            capsule_golden,
            "41323279c755ea82ff1f79e0d6b1023e3454b70a2c5d289c3cae55dea9b6d4a9",
        ),
        (stimulus, "ecec30fd7df8bafd49fb65e2e531aa37e41f14cebead03b1eec88916649e5706"),
        (tensor, "388127f1204e501eb37bc6572f088fae864c8311e98a75e123b6d6442b463f3a"),
        (
            commandbuffer,
            "9198f6b020d0aaabbc68a9c7a59fd555be2fa9f3307d3c34e40c1ea362c66d5e",
        ),
    ):
        checked(Path(module.__file__), fingerprint)
    return stimulus.fill, capsule_golden.golden


def capsule_digest(path):
    """Historical selection fingerprint for a flat capsule directory."""
    h = hashlib.sha256()
    for entry in sorted(path.iterdir()):
        if not entry.is_file() or entry.is_symlink():
            raise ValueError(f"Unexpected frozen capsule member {entry}")
        h.update(json.dumps([entry.name, digest(entry)]).encode())
    return h.hexdigest()


def unpack(value, arrays):
    if isinstance(value, dict) and "$array" in value:
        array = arrays[value["key"]]
        if list(array.shape) != value["shape"] or array.dtype.str != value["dtype"]:
            raise ValueError("Frozen array type/shape mismatch")
        h = hashlib.sha256(f"{array.dtype.str}|{list(array.shape)}|".encode())
        h.update(array.tobytes())
        if h.hexdigest() != value["sha256"]:
            raise ValueError("Frozen array digest mismatch")
        return array
    return np.asarray(value)


def typed(values, dtype):
    array = np.asarray(values)
    result = array.astype(DTYPES[dtype], copy=False)
    if not np.array_equal(result, array, equal_nan=True):
        raise ValueError(f"Historical values cannot be represented as {dtype}")
    return result


def scale_case(directory, fingerprint, evaluator):
    if capsule_digest(directory) != fingerprint:
        raise ValueError(f"Historical capsule fingerprint mismatch for {directory}")
    cap = yaml.safe_load((directory / "capsule.yaml").read_bytes())
    source_sha = digest(directory / cap["interface_mlir"])
    model = CapsuleModule(cap, source_sha)
    saved, outputs, origins = {}, {}, []
    if (directory / "golden.yaml").exists():
        doc = yaml.safe_load((directory / "golden.yaml").read_bytes())
        with np.load(directory / "golden.npz", allow_pickle=False) as arrays:
            for name, spec in (
                doc.get("oracle_provenance", {}).get("inputs", {}).items()
            ):
                saved[name] = unpack(spec["decoded"], arrays).reshape(spec["shape"])
            outputs = {
                name: unpack(value, arrays) for name, value in doc["outputs"].items()
            }
        reference = "retained_golden"
    else:
        outputs = evaluator[1](cap, directory)
        reference = "regenerated_original_evaluator"
    args = []
    for spec in cap["inputs"]:
        name = spec["name"]
        if name in saved:
            values = saved[name]
            origins.append("retained")
        else:
            values = evaluator[0](
                name, tuple(spec["shape"]), *cap.get("stimulus_range", (0, 3))
            )
            origins.append("original_deterministic_fill")
        array = np.asarray(values, dtype=DTYPES[spec["dtype"]]).reshape(spec["shape"])
        args.append(torch.from_numpy(array))
    # Expected output order belongs to the source, regardless of YAML key order.
    attrs = model.attrs
    if model.op == "component_program":
        names = [out["name"] for out in attrs["program"]["outputs"]]
    else:
        names = attrs.get("outs", [attrs.get("out", "Y0")])
    if set(names) != set(outputs):
        raise ValueError(f"Output membership mismatch for {directory}")
    policy = cap["numeric_policy"]
    expected = tuple(
        typed(outputs[n], policy.get("outputs", {}).get(n, policy)["dtype"])
        for n in names
    )
    return (
        model,
        tuple(args),
        expected,
        {
            "source_sha256": source_sha,
            "reference": reference,
            "input_origins": dict(Counter(origins)),
            "numeric_policy": policy,
        },
    )


def check_results(actual, expected):
    results = []
    for a, b in zip(actual, expected, strict=True):
        a = a.detach().cpu().numpy()
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(
                f"Output ABI mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
            )
        # The declared historical float policies for these cases specify atol=rtol=0.
        matches = np.equal(a, b)
        results.append(
            {
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "elements": a.size,
                "mismatches": int(np.count_nonzero(~matches)),
                "reference_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
            }
        )
    return results


def frontend_check(model, args, expected, destination):
    try:
        from m2m import convert

        converted = convert(model, args)
        converted.module.verify()
        destination.write_text(converted.mlir_text)
        checks = check_results(converted.exported_program.module()(*args), expected)
        opaque = list(converted.opaque_calls)
        status = (
            "verified"
            if not opaque and all(r["mismatches"] == 0 for r in checks)
            else "incomplete"
        )
        return {
            "status": status,
            "sha256": digest(destination),
            "opaque_calls": opaque,
            "outputs": checks,
        }
    except Exception as exc:  # noqa: BLE001 -- retain each refusal in the campaign ledger
        return {"status": "refused", "reason": f"{type(exc).__name__}: {exc}"}


def replay(campaign, out, *, suite=None, name=None, mlir=False):
    roster = json.loads(
        checked(
            campaign / "joint_final_coverage/coverage.json", ROSTER_SHA
        ).read_bytes()
    )
    scale = campaign / "private_corpus_input/scalability"
    pins = json.loads(checked(scale / "selection.json", SELECTION_SHA).read_bytes())[
        "cases"
    ]
    if set(pins) != set(roster["groups"]["scalability"]["obligations"]):
        raise ValueError("Scalability selection differs from deadline roster")
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    evaluator = None
    for group in ("scalability", "programs"):
        if suite and group != suite:
            continue
        for case, obligation in roster["groups"][group]["obligations"].items():
            if name and name != case:
                continue
            row = {
                "case": case,
                "group": group,
                "historical_obligation": obligation,
                "device_execution": "not_run",
                "status": "refused",
            }
            try:
                if group == "scalability":
                    evaluator = evaluator or original_evaluator()
                    model, args, expected, info = scale_case(
                        scale / "cases" / case, pins[case], evaluator
                    )
                    row.update(info)
                else:
                    directory = (
                        campaign
                        / "joint_final_coverage/programs/source_snapshot/_perf"
                        / case
                    )
                    model, args, expected = program_case(directory)
                    row.update(
                        reference="retained_complete_pt2e_integer_reference",
                        input_origin="retained_inputs_and_weights",
                        source_sha256=digest(directory / "frontend-trace.json"),
                    )
                export = torch.export.export(model, args)
                (out / f"{case}.torch.txt").write_text(export.graph_module.code)
                row["input_sha256"] = [
                    hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()
                    for tensor in args
                ]
                row["outputs"] = check_results(export.module()(*args), expected)
                if mlir:
                    row["frontend"] = frontend_check(
                        model, args, expected, out / f"{case}.mlir"
                    )
                row["status"] = (
                    "mismatch"
                    if any(r["mismatches"] for r in row["outputs"])
                    else "exact"
                )
            except Exception as exc:  # noqa: BLE001 -- retain each refusal in the campaign ledger
                row["reason"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print(f"{group} {case} {row['status']}", flush=True)
    if not rows:
        raise ValueError("No selected original obligations")
    report = {
        "roster_sha256": ROSTER_SHA,
        "scalability_selection_sha256": SELECTION_SHA,
        "scope": "PyTorch CPU exported program numerical replay, excluding placement, native tiers and timing",
        "torch": torch.__version__,
        "counts": dict(Counter(r["status"] for r in rows)),
        "cases": rows,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", choices=("scalability", "programs"))
    parser.add_argument("--name")
    parser.add_argument(
        "--mlir",
        action="store_true",
        help="Also verify model2MLIR conversion and its exported module",
    )
    options = parser.parse_args()
    report = replay(
        options.campaign,
        options.out,
        suite=options.suite,
        name=options.name,
        mlir=options.mlir,
    )
    incomplete = any(
        row.get("frontend", {}).get("status", "verified") != "verified"
        for row in report["cases"]
    )
    raise SystemExit(int(set(report["counts"]) != {"exact"} or incomplete))
