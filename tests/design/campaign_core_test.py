import os
from pathlib import Path

import pytest
import torch
from campaign_core import IntegerLayer, frozen_cases, readout, replay


def test_shift_rounding_and_per_column_ties():
    rows = torch.tensor([[1, -3], [5, -1], [1024, -1920]], dtype=torch.int32)
    shift = {"epilogue": ["requant"], "requant_shift": 1, "output_dtype": "i8"}
    column = {
        "epilogue": ["acc_scale"],
        "acc_scale_by_column": [0.5, 0.25],
        "output_dtype": "i8",
    }
    assert readout(rows, shift, {}).tolist() == [[1, -1], [3, 0], [127, -128]]
    assert readout(rows, column, {}).tolist() == [[0, -1], [2, 0], [127, -128]]


def test_export_preserves_each_readout_of_shared_weight():
    model = IntegerLayer(
        {
            "inputs": [{"name": n} for n in ("W", "X", "U")],
            "operation": {
                "op": "resident_reuse",
                "attributes": {
                    "weight": "W",
                    "matmuls": [
                        {
                            "lhs": "X",
                            "out": "positive",
                            "epilogue": ["relu"],
                            "output_dtype": "i8",
                        },
                        {"lhs": "U", "out": "raw", "output_dtype": "i32"},
                    ],
                },
            },
        }
    )
    args = tuple(
        torch.tensor(x, dtype=torch.int8) for x in ([[2], [-3]], [[-1, 1]], [[2, 3]])
    )
    outputs = torch.export.export(model, args).module()(*args)
    assert torch.equal(outputs["positive"], torch.tensor([[0]], dtype=torch.int8))
    assert torch.equal(outputs["raw"], torch.tensor([[-5]], dtype=torch.int32))


def test_frozen_integer_layers(tmp_path):
    env = [
        os.environ.get(k)
        for k in (
            "GEMMINI_FROZEN_CAMPAIGN",
            "GEMMINI_FROZEN_FRAMEWORK",
            "GEMMINI_BACKEND_PYTHON",
        )
    ]
    if not all(env):
        pytest.skip("requires frozen October campaign, framework and compiler Python")
    campaign, framework, backend_python = (Path(p).absolute() for p in env)
    cases, fill = frozen_cases(campaign, framework)
    assert len(cases) == 88
    for name in cases:
        row = replay(
            campaign / "private_corpus_input/public" / name,
            tmp_path / name,
            fill,
            backend_python,
            campaign / "joint_frozen_submission/compiler.py",
            mlir=True,
        )
        assert row["pytorch_status"] == "passed" and not row["frontend"]["opaque_calls"]
