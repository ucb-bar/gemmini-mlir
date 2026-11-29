"""PyTorch parity with selected full-model Gemmini interfaces and real captured calls."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from full_model_replay import replay

# The source and fixture receipts of the 2026-11-17 selected Gemmini study.
PHASES = [
    (
        "resnet50/model",
        "resnet-catalog-regeneration-v2",
        41,
        "55be989616a0ac886906c6c7a405a7f4c09f9c4b729c74e9f29b932d05146927",
        "29e88a31484706bb885da1c8e052b33c1e15ff32d992862b184c3cfcb8dd46ea",
    ),
    (
        "tiny_llama/prefill",
        "tiny-prefill-catalog-regeneration-v3",
        8,
        "c718dc811e01ac992e73de32e441a706afe1231fed290a3b4c20a4448c4f1e23",
        "1b28dc5c5c2b5feded54936bc66a50c31124f8c2a6f3d5fabc16a52d2b235b1e",
    ),
    (
        "tiny_llama/decode",
        "tiny-decode-catalog-regeneration-v2",
        8,
        "583c2ff92a8e0ba3113a4c8450b2bdd9bf4c21fa9f6876e6f34cc97a154c0063",
        "a8141a9816562f1c2e42de0f34085ab3957895858c47c47373bc8d005843becb",
    ),
    (
        "smolvla/prefix_encode",
        "smolvla-prefix_encode-preparation-v1",
        14,
        "dac4fb1936eda3037297aa153025a3ebd25212db8dea9da167be14ada557adaa",
        "5e8dea74c4ff49df3c7fd2d9ee2ce15b260b565b90239240a525c5ffdb39becb",
    ),
    (
        "smolvla/flow_denoise",
        "smolvla-flow_denoise-preparation-v1",
        14,
        "5c53b782cd6bee3f952fbe995097733fb46c17585cc5f937126a53b07b15f7e6",
        "449c85fe8e924eceae474ecb4d22d377e49f77ab530ecddd05adc81a7201f4c6",
    ),
    (
        "smolvla/action_decode",
        "smolvla-action_decode-preparation-v1",
        0,
        "a78167c47681c4baacda72943392039268c2fb2bba6b5aa27f6252d64804045a",
        "883fac53754d2f5677625d4797b58de440576df07bea0ed06f8e33e84b1ac039",
    ),
]

SAVED_CASES = [
    (
        PHASES[0],
        "resnet-matched-boundaries-v1",
        "visible/v00/model/calls.json",
        54,
        "382699fda2397e9ce717fe75b7bc2feee04998bdca1db46efe7eb3d9579fca8a",
    ),
    (
        PHASES[1],
        "tiny-prefill-reference-evaluation-v1",
        "calls.json",
        22,
        "6265dbc7b0b648f9aa7e1e738c05a2c8b6ad619f2365c79ca972b9a133dd291c",
    ),
]


def data_root(variable):
    if variable not in os.environ:
        pytest.skip(f"requires {variable}")
    return Path(os.environ[variable]).resolve()


@pytest.mark.parametrize(
    "phase, directory, count, catalog_sha, signatures_sha",
    PHASES,
    ids=[p[0] for p in PHASES],
)
def test_selected_interface(
    phase, directory, count, catalog_sha, signatures_sha, tmp_path
):
    base = data_root("GEMMINI_FULL_MODEL_STUDY")
    donor = data_root("MERLIN_FULL_MODEL_DONOR")
    # Isolate the historical reference interpreter from the installed Merlin package.
    source_roots = [donor / "src", *(donor / "packages").glob("*/src")]
    script = Path(__file__).with_name("full_model_vectors.py")
    report = tmp_path / "generated.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--program",
            str(base / directory / "program"),
            "--catalog-sha",
            catalog_sha,
            "--signatures-sha",
            signatures_sha,
            "--graphs",
            str(tmp_path / "graphs"),
            "--out",
            str(report),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, source_roots))},
    )
    result = json.loads(report.read_text())
    assert result["exported_programs"] == count
    assert bool(result["outputs_checked"]) == bool(count)


@pytest.mark.parametrize(
    "phase, directory, calls, count, calls_sha",
    SAVED_CASES,
    ids=[r[0][0] for r in SAVED_CASES],
)
def test_recorded_calls(phase, directory, calls, count, calls_sha, tmp_path):
    root = data_root("GEMMINI_FULL_MODEL_STUDY")
    _, program, symbols, _, signatures_sha = phase
    with torch.inference_mode():
        report = replay(
            root / directory / calls,
            root / program / "program/dev/device_signatures.json",
            root / directory / "blobs",
            calls_sha256=calls_sha,
            signatures_sha256=signatures_sha,
        )
    assert report["exported_programs"] == symbols
    assert len(report["calls"]) == count
    (tmp_path / "recorded.json").write_text(json.dumps(report, indent=2))
