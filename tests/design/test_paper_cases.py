"""Generate one PyTorch regression for every selected frozen kernel-study case."""

import os
from pathlib import Path

import pytest

from merlin.contracts import load_design


def pytest_generate_tests(metafunc):
    study = os.environ.get("GEMMINI_PAPER_STUDY")
    rows = []
    if study:
        from paper_cases import cases

        rows = cases(Path(study))
    metafunc.parametrize("case", rows, ids=[r["case_id"] for r in rows])


def test_paper_pytorch(case, tmp_path):
    from paper_cases import replay

    if not (spec := os.environ.get("MERLIN_DESIGN_SPEC")):
        pytest.skip("requires MERLIN_DESIGN_SPEC")
    replay(
        Path(os.environ["GEMMINI_PAPER_STUDY"]),
        case,
        tmp_path / case["case_id"],
        load_design(Path(spec)),
    )
