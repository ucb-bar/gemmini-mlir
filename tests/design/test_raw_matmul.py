"""Run a spec-generated PyTorch workload through prepared MLIR and Gemmini Spike."""

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from merlin.api import prepare
from merlin.compiler.global_opt import discover
from merlin.contracts import load_design
from merlin.contracts.isa import decode
from merlin.testgen.workload import write_workload

BACKEND = Path(__file__).resolve().parents[2]


def test_drained_schedule_changes_only_completion():
    from types import SimpleNamespace

    from conversion.input_to_matrix.raw_matmul import emit

    design = SimpleNamespace(software={
        "programming": {
            "hazard_policy": "hardware_reservation_station",
            "completion": {"buffers": "platform_host_visibility"},
        },
    })
    for parameters in ({}, {"bias_argument": 2, "scale": 0.5, "relu": True}, {"batch": 2}):
        stream = emit(19, 17, 437, design, "matmul", parameters=parameters)
        drained = emit(19, 17, 437, design, "matmul", parameters=parameters, schedule="stream_tiles_drained")
        assert drained.count("gemmini_fence();") == 1
        before_fence, _ = drained.split("gemmini_fence();")
        assert before_fence.rstrip().splitlines()[-1].lstrip().startswith("gemmini_extended_mvout(")
        assert (drained.replace("            gemmini_fence();\n", "")
                == stream.replace("    gemmini_fence();\n", ""))
    design.software["programming"]["completion"]["buffers"] = "local_retirement"
    with pytest.raises(ValueError, match="host-visible completion"):
        emit(19, 17, 437, design, "matmul", schedule="stream_tiles_drained")


def array_literal(array):
    if array.ndim == 1:
        return "{" + ",".join(map(str, array)) + "}"
    return "{" + ",".join(array_literal(row) for row in array) + "}"


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        path = os.environ.get("MERLIN_DESIGN_SPEC")
        rows = load_design(Path(path)).application["matmuls"] if path else []
        metafunc.parametrize("case", [row["name"] for row in rows])


@pytest.mark.parametrize("kind", ["raw", "scaled", "batched"])
def test_capture_and_execute(case, kind, tmp_path):
    from m2m.capture import capture

    required = ["MERLIN_DESIGN_SPEC", "GEMMINI_HEADERS", "RISCV_TOOLS"]
    if missing := [key for key in required if not os.environ.get(key)]:
        pytest.skip("requires " + ", ".join(missing))
    design = load_design(Path(os.environ["MERLIN_DESIGN_SPEC"]))
    workload = tmp_path / "workload"
    scaled = kind == "scaled"
    write_workload(design, case, workload, scaled=scaled, batched=kind == "batched")
    bundle = capture(workload, format="as_authored", out=tmp_path / "bundle")
    (program,) = prepare(bundle)
    spec = importlib.util.spec_from_file_location(
        "raw_matmul", BACKEND / "conversion/input_to_matrix/raw_matmul.py"
    )
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    (tmp_path / "kernel.c").write_text(backend.lower(program.prepared_text, design))
    tools = Path(os.environ["RISCV_TOOLS"])
    headers = Path(os.environ["GEMMINI_HEADERS"])
    cc = [tools / "bin/riscv64-unknown-elf-gcc", "-O2", "-static", "-I", headers]
    subprocess.run([*cc, "-c", "kernel.c", "-o", "kernel.o"], cwd=tmp_path, check=True)
    with np.load(bundle / "programs/forward/inputs.npz") as inputs:
        lhs, rhs, *extra = [
            inputs[row["key"]] for row in program.program.record["arguments"]
        ]
    expected = lhs.astype(np.int64) @ rhs.astype(np.int64)
    if scaled:
        (bias,) = extra
        expected = np.clip(
            np.rint(np.maximum(expected + bias, 0) * 0.5), -128, 127
        ).astype(np.int8)
    disassembly = subprocess.check_output(
        [tools / "bin/riscv64-unknown-elf-objdump", "-d", "kernel.o"],
        cwd=tmp_path,
        text=True,
    )
    commands = set()
    for line in disassembly.splitlines():
        cols = line.split()
        if len(cols) >= 2 and cols[0].endswith(":") and len(cols[1]) == 8:
            try:
                commands.add(decode(design.isa["instructions"], int(cols[1], 16))[0])
            except ValueError:
                pass
    assert {"MVIN", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT"} <= commands
    with np.load(bundle / "programs/forward/outputs.npz") as outputs:
        np.testing.assert_array_equal(outputs["out0"], expected)
    m, k = lhs.shape[-2:]
    n = rhs.shape[-1]
    batch = f"[{lhs.shape[0]}]" if lhs.ndim == 3 else ""
    output_type = "int8_t" if scaled else "int32_t"
    bias_arg = f"const int32_t bias[{n}], " if scaled else ""
    bias_array = (
        f"static int32_t bias[{n}] = {array_literal(extra[0])};" if scaled else ""
    )
    call = "a, b, bias, c" if scaled else "a, b, c"
    index = "c[b][i][j]" if batch else "c[i][j]"
    planes = lhs.shape[0] if batch else 1
    main = f"""#include <stdint.h>
#include <stdio.h>
void run(const int8_t a{batch}[{m}][{k}], const int8_t b{batch}[{k}][{n}], {bias_arg}{output_type} c{batch}[{m}][{n}]);
static int8_t a{batch}[{m}][{k}] = {array_literal(lhs)};
static int8_t b{batch}[{k}][{n}] = {array_literal(rhs)};
{bias_array}
static {output_type} c{batch}[{m}][{n}];
int main(void) {{
    run({call});
    for (int b = 0; b < {planes}; ++b)
      for (int i = 0; i < {m}; ++i)
        for (int j = 0; j < {n}; ++j) printf("%d\\n", {index});
    return 0;
}}
"""
    (tmp_path / "main.c").write_text(main)
    subprocess.run(
        [*cc, "main.c", "kernel.o", "-lm", "-o", "program"], cwd=tmp_path, check=True
    )
    executed = subprocess.run(
        [
            tools / "bin/spike",
            "--extension=gemmini",
            tools / "riscv64-unknown-elf/bin/pk",
            "program",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": str(tools / "lib")
            + ":"
            + os.environ.get("LD_LIBRARY_PATH", ""),
        },
    )
    numbers = [
        int(line) for line in executed.stdout.splitlines() if line.lstrip("-").isdigit()
    ]
    np.testing.assert_array_equal(np.array(numbers).reshape(expected.shape), expected)
    regions = discover(design, program.prepared_text)["regions"]
    realized = regions[-1]  # sole complete region of this single-output witness
    receipt = {
        "schema": "merlin.device_witness.v1",
        "engine": "spike",
        "comparison": "exact",
        "design_sha256": design.sha256,
        "bundle_sha256": hashlib.sha256(
            (bundle / "bundle.json").read_bytes()
        ).hexdigest(),
        "program": program.name,
        "prepared_sha256": program.prepared_sha256,
        "region": realized,
        "instructions": sorted(commands),
        "object_sha256": hashlib.sha256(
            (tmp_path / "kernel.o").read_bytes()
        ).hexdigest(),
        "elf_sha256": hashlib.sha256((tmp_path / "program").read_bytes()).hexdigest(),
        "outputs_checked": int(expected.size),
    }
    (tmp_path / "device-witness.json").write_text(json.dumps(receipt, indent=2))
