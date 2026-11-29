"""Verify the test selection before any archived Python loader can run."""

import os
from pathlib import Path

import pytest
from campaign_early import ROSTERS, pinned_cohort


def test_unrecognized_roster_rejected(tmp_path):
    folder = tmp_path / "joint_final_coverage"
    folder.mkdir()
    (folder / "coverage.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected October 26 campaign"):
        pinned_cohort(tmp_path, ROSTERS[0])


def test_early_fixture_identity():
    roots = [os.environ.get(key) for key in ("GEMMINI_FRESH4", "GEMMINI_FRESH5")]
    if not all(roots):
        pytest.skip("set GEMMINI_FRESH4 and GEMMINI_FRESH5 to the October 26 archives")
    first, second = [
        pinned_cohort(Path(folder), sha)
        for folder, sha in zip(roots, ROSTERS, strict=True)
    ]
    assert len(first) == 159
    assert first.keys() == second.keys()
