"""Checks for explicit quantized boundaries and the optional archived cohort."""

import os
from pathlib import Path

import pytest
import torch
from campaign_fused import FusedCapsule, replay


def test_residual_add_reads_committed_i8():
    spec = {
        "inputs": [{"name": n} for n in ("x", "w", "skip")],
        "operation": {
            "op": "residual_seam",
            "attributes": {
                "lhs": "x",
                "weight": "w",
                "rhs": "skip",
                "out": "y",
                "acc_scale": 1.0,
                "lhs_scale": 1.0,
                "rhs_scale": 1.0,
                "add_epilogue": [],
            },
        },
    }
    args = tuple(torch.tensor([[v]], dtype=torch.int8) for v in (100, 2, -100))
    model = FusedCapsule(spec)
    expected = torch.tensor([[27]], dtype=torch.int8)
    assert torch.equal(model(*args)["y"], expected)
    assert torch.equal(torch.export.export(model, args).module()(*args)["y"], expected)


def test_archived_fused_campaign(tmp_path):
    paths = [
        os.environ.get(k) for k in ("GEMMINI_CAPSULE_RUN", "GEMMINI_CALIBRATION_RUN")
    ]
    if not all(paths):
        pytest.skip(
            "set GEMMINI_CAPSULE_RUN and GEMMINI_CALIBRATION_RUN to replay frozen outputs"
        )
    run, calibration = map(Path, paths)
    names = sorted(
        p.name
        for p in (run / "private_corpus_input/public").iterdir()
        if p.name.startswith(("CH_", "P"))
    )
    assert len(names) == 15
    records = [replay(run, n, tmp_path / n, calibration) for n in names]
    assert sum(len(r["exported"]) for r in records) == 37
