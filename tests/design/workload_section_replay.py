"""Pytest entry point copied beside a generated sections.json and its exported PyTorch programs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent


@pytest.mark.parametrize("case", json.loads((ROOT / "sections.json").read_text())["sections"],
                         ids=lambda case: case["directory"])
def test_section(case):
    folder = ROOT / case["directory"]
    inputs = folder / "tensors.npz"
    program = folder / "program.pt2"
    for path, key in [(inputs, "npz_sha256"), (program, "export_sha256")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case[key]
    module = torch.export.load(program).module()
    with np.load(inputs, allow_pickle=False) as data:
        result = module(torch.from_numpy(data["lhs"]), torch.from_numpy(data["rhs"]))
        for actual, name in zip(result, ("product", "cast"), strict=True):
            torch.testing.assert_close(actual, torch.from_numpy(data[name]), rtol=0, atol=0)
