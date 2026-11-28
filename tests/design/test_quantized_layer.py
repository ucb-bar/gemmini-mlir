"""Calibrate an ordinary floating layer using the numerical design contract."""

import json
import os
from pathlib import Path

import pytest

from merlin.api import prepare, verify
from merlin.compiler.global_opt import discover
from merlin.contracts import load_design
from merlin.contracts.readout import recipe
from merlin.testgen.workload import write_workload


def test_torchao_layer(tmp_path):
    from m2m.capture import capture

    if not (spec := os.environ.get("MERLIN_DESIGN_SPEC")):
        pytest.skip("requires MERLIN_DESIGN_SPEC")
    design = load_design(Path(spec))
    case = design.application["matmuls"][0]
    workload = tmp_path / "workload"
    write_workload(design, case["name"], workload, linear=True)
    policy = tmp_path / "recipe.json"
    policy.write_text(json.dumps(recipe(design, case["mapping"], calibration_count=8)))
    bundle = capture(workload, format="int8", recipe=policy, out=tmp_path / "bundle")
    (program,) = prepare(bundle)
    capture_record = program.program.record["quantization"]
    assert capture_record["calibration_samples"] == 8
    assert capture_record["integer_contractions"] == 1
    assert discover(design, program.prepared_text)["regions"]
    assert verify(bundle)["ok"]
