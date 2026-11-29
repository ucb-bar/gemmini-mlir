"""Small source-only regression and optional frozen-campaign replays."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from campaign_scale import check_results, replay
from campaign_scale_ops import CapsuleModule


def test_host_island_narrows_before_low_bit_xor():
    capsule = {
        "inputs": [{"name": n} for n in ("lhs", "weight0", "weight1")],
        "operation": {
            "op": "host_island_seam",
            "attributes": {
                "lhs": "lhs",
                "weight0": "weight0",
                "weight1": "weight1",
                "host_transform": "xor_low_bit",
                "xor_mask": 1,
            },
        },
    }
    args = tuple(
        torch.tensor(v, dtype=torch.int8)
        for v in ([[127, -128]], [[2, 0], [0, 2]], [[1], [1]])
    )
    model = torch.export.export(CapsuleModule(capsule, ""), args).module()
    # [254, -256] saturates to [127, -128], which becomes [126, -127].
    result = check_results(model(*args), (np.array([[-1]], np.int32),))
    assert result[0]["mismatches"] == 0
    assert (
        check_results(model(*args), (np.array([[0]], np.int32),))[0]["mismatches"] == 1
    )


@pytest.mark.parametrize(
    ("suite", "cases", "elements"),
    [("scalability", 40, 10953961), ("programs", 3, 135424)],
)
def test_selected_campaign(suite, cases, elements, tmp_path):
    campaign = os.environ.get("GEMMINI_FROZEN_CAMPAIGN")
    if not campaign:
        pytest.skip("Set GEMMINI_FROZEN_CAMPAIGN to the October campaign directory")
    result = replay(Path(campaign), tmp_path, suite=suite)
    assert result["counts"] == {"exact": cases}
    assert (
        sum(o["elements"] for row in result["cases"] for o in row["outputs"])
        == elements
    )
