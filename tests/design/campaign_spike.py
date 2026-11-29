"""Re-execute the final campaign's retained core ELFs with its Gemmini Spike."""

import argparse
import hashlib
import json
import math
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np
import yaml
from campaign_core import ROSTER_SHA
from campaign_fused import archived_outputs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(build, fixture, instrument, decoder_type, calibration, campaign, out):
    elf = build / "package_kernel.elf"
    expected_hash = json.loads((build / "readback_build.json").read_bytes())[
        "elf_sha256"
    ]
    if sha(elf) != expected_hash:
        raise ValueError(f"ELF identity differs for {fixture.name}")
    oracle, refs, _ = archived_outputs(fixture, build, calibration, campaign)
    policy = yaml.safe_load((fixture / "capsule.yaml").read_bytes())["numeric_policy"]
    bound = policy["atol"] if policy["compare"] == "bounded_int" else 0
    out.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(
        [instrument / "bin/spike", "--extension=gemmini", elf],
        cwd=out,
        timeout=180,
        capture_output=True,
        check=True,
        env={**os.environ, "LD_LIBRARY_PATH": str(instrument / "lib")},
    )
    console = (run.stdout + run.stderr).decode()
    (out / "spike.log").write_text(console)
    if "DONE" not in console.splitlines():
        raise ValueError("missing completion from bare-metal harness")
    decoder, values = decoder_type(), {}
    for line in console.splitlines():
        decoder.consume(line.split(), values)
    decoder.require_closed()
    declared = json.loads((build / "command_buffer.json").read_bytes())["tensors"]
    if not set(refs) <= set(values) or any(
        name not in declared or declared[name]["role"] != "output" for name in values
    ):
        raise ValueError(f"output identity differs: {list(values)} versus {list(refs)}")
    checks = {}
    for name, expected in refs.items():
        actual = np.asarray(values[name], dtype=np.int64)
        # The transport flattens the outer dimensions of each logical tensor.
        if actual.shape != (math.prod(expected.shape[:-1]), expected.shape[-1]):
            raise AssertionError(
                f"wire shape {actual.shape} for {name} differs from {expected.shape}"
            )
        max_error = int(
            np.abs(actual.reshape(expected.shape) - expected).max(initial=0)
        )
        if max_error > bound:
            raise AssertionError(f"{name}: max error {max_error} exceeds {bound}")
        checks[name] = {
            "elements": expected.size,
            "max_abs_error": max_error,
            "atol": bound,
        }
    report = {
        "case": fixture.name,
        "elf_sha256": expected_hash,
        "oracle": oracle,
        "outputs": checks,
        "additional_wire_outputs_without_logical_golden": sorted(
            set(values) - set(refs)
        ),
    }
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign", "framework", "instrument", "calibration-run", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    args = cli.parse_args()
    roster = args.campaign / "joint_final_coverage/coverage.json"
    decoder = args.framework / "src/merlin/runtime/out_b64.py"
    if (
        sha(roster) != ROSTER_SHA
        or sha(decoder)
        != "6592636e37a28a97f04b2fe5ff4245367d7d42cf1a5ab4a6a2c7ec256720558a"
        or sha(args.instrument / "bin/spike")
        != "5df9c82ca3e921823da8606284a258b491541defbafee4586fb938639e03c6b9"
        or sha(args.instrument / "lib/libgemmini.so")
        != "2dbd8445376cdda0df63abcf217c7a19f974d34a16ada21b549ed82fffd718eb"
    ):
        raise ValueError("campaign, readback protocol or Spike runtime differs")
    decoder_type = runpy.run_path(str(decoder))["OutB64Decoder"]
    root = args.campaign / "joint_final_coverage/core/runs/gemmini-capsule-bench"
    results = []
    for name in json.loads(roster.read_bytes())["groups"]["core"]["obligations"]:
        build = root / name / "generated"
        if not (build / "package_kernel.elf").is_file():
            continue
        try:
            results.append(
                replay(
                    build,
                    args.campaign / "private_corpus_input/public" / name,
                    args.instrument,
                    decoder_type,
                    args.calibration_run,
                    args.campaign,
                    args.out / name,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"{name}: {exc}") from exc
    if len(results) != 102:
        raise ValueError("expected an ELF for each of 102 core execution cases")
    (args.out / "rows.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results)} frozen executables passed on Spike")


if __name__ == "__main__":
    main()
