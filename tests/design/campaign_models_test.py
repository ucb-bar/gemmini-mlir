"""Portable nested-trace example and optional complete frozen source replay."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from campaign_models import execute


def node(graph, op, target, args=(), **fields):
    return {
        "graph_id": "g:quantized:" + graph,
        "id": graph + "/" + target,
        "op": op,
        "target": target,
        "args": list(args),
        "kwargs": {},
        **fields,
    }


def ref(node):
    return {"node_id": node["id"]}


def test_nested_quantized_graph_preserves_input_and_weight_bindings():
    metadata = [{"shape": [2], "dtype": "int32"}]
    x = node("root", "placeholder", "x", results=metadata, input_kind="USER_INPUT")
    w = node(
        "root",
        "placeholder",
        "p_weight",
        results=metadata,
        input_kind="PARAMETER",
        input_target="weight",
    )
    submodule = node("root", "get_attr", "submod_1")
    pair = node(
        "root",
        "call_function",
        "wrap_with_set_grad_enabled",
        [False, ref(submodule), ref(x), ref(w)],
    )
    product = node(
        "root", "call_function", "<built-in function getitem>", [ref(pair), 0]
    )
    increment = node("root", "call_function", "aten.add.Tensor", [ref(product), ref(x)])
    outer_output = node("root", "output", "output", [[ref(increment), ref(product)]])
    left = node("submod_1", "placeholder", "lhs", results=metadata)
    right = node("submod_1", "placeholder", "rhs", results=metadata)
    mul = node("submod_1", "call_function", "aten.mul.Tensor", [ref(left), ref(right)])
    inner_output = node("submod_1", "output", "output", [[ref(mul)]])
    trace = {
        "graphs": {
            "quantized": {
                "nodes": [
                    x,
                    w,
                    submodule,
                    pair,
                    product,
                    increment,
                    outer_output,
                    left,
                    right,
                    mul,
                    inner_output,
                ]
            }
        }
    }
    inputs = {"x": torch.tensor([-3, 4], dtype=torch.int32)}
    weights = {"weight": torch.tensor([2, -5], dtype=torch.int32)}
    manifest = {
        "0": {"kind": "input", "name": "x"},
        "1": {"kind": "param", "weight": "weight"},
    }

    outputs, census = execute(trace, "quantized", weights, manifest, inputs)
    assert [tensor.tolist() for tensor in outputs] == [[-9, -16], [-6, -20]]
    assert all(tensor.dtype == torch.int32 for tensor in outputs)
    assert census == {
        "<built-in function getitem>": 1,
        "aten.add.Tensor": 1,
        "aten.mul.Tensor": 1,
        "wrap_with_set_grad_enabled": 1,
    }
    with pytest.raises(ValueError, match="weight mismatch"):
        execute(
            trace,
            "quantized",
            weights,
            {**manifest, "1": {"kind": "param", "weight": "x"}},
            inputs,
        )


def test_frozen_model_graphs(tmp_path):
    campaign = os.environ.get("GEMMINI_FROZEN_CAMPAIGN")
    if not campaign:
        pytest.skip("Set GEMMINI_FROZEN_CAMPAIGN to the October archive")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("campaign_models.py")),
            campaign,
            str(tmp_path),
            "--diagnose-silu",
        ],
        env={
            **os.environ,
            "ATEN_CPU_CAPABILITY": "default",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=True,
    )
    rows = json.loads((tmp_path / "rows.json").read_text())
    assert len(rows) == 12
    assert all(row["pytorch_status"] == "pass" for row in rows)
    outputs = [output for row in rows for output in row["outputs"]]
    assert (
        len(outputs) == 19
        and sum(output["elements"] for output in outputs) == 3_826_270
    )
    assert all(
        output["actual_sha256"] == output["expected_sha256"] for output in outputs
    )
    regressions = [row for row in rows if row["prepared_status"] == "fail"]
    assert [row["historical_obligation"] for row in regressions] == [
        "tiny_llama/prefill"
    ]
    probe = regressions[0]["silu_diagnostic"]
    assert (
        probe["executed_replacements"] == 22
        and probe["matches_every_prepared_output_byte"]
    )
