"""Audit current Gemmini dispatch discovery, whole-program lowering and Spike.

Pass --captures the campaign replay directory containing rows.json and the per-case
forward.mlir files. To grade accepted single matrix products, also pass the frozen
October --campaign directory, RISC-V --tools and gemmini-rocc-tests --headers.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from paper_device import BACKEND, emitted_commands

from merlin.compiler.frontend import ir
from merlin.compiler.global_opt import discover
from merlin.contracts import load_design


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f"Digest mismatch: {path}")
    return raw


def abi_diagnostics(block, regions):
    """Observe the returned candidate's actual operand binding, including reversed arguments."""
    operations = list(block.ops)
    args = list(block.args)
    result = block.last_op.operands
    observed = []
    for region in regions:
        dot = operations[region["ops"][0]]
        observed.append(
            {
                "exit": region["exit"],
                "operation_indices": region["ops"],
                "operand_argument_indices": [
                    args.index(x) if x in args else None for x in dot.inputs
                ],
                "produces_single_return": len(result) == 1
                and result[0].owner is operations[region["ops"][-1]],
            }
        )
    return {
        "arguments": [str(x.type) for x in args],
        "returns": [str(x.type) for x in result],
        "regions": observed,
    }


def refusal_detail(abi):
    if len(abi["returns"]) != 1:
        return f"The function returns {len(abi['returns'])} values, but lowering requires one."
    if not abi["regions"]:
        return "No registered dispatch rule recognized a candidate."
    returned = [r for r in abi["regions"] if r["produces_single_return"]]
    if not returned:
        return "No candidate produces the function's single returned value directly."
    positions = [r["operand_argument_indices"] for r in returned]
    if all(p != [0, 1] for p in positions):
        return f"Returned contraction operand positions {positions} differ from the required [0, 1]. Null denotes an intermediate value."
    return "Candidate return and first-two-argument checks are insufficient to satisfy the remaining whole-program guards."


def raw_witness(fixture, record, block):
    """Decode the original ordered signed input byte strings and host-eager integer outputs."""
    pins = record["fixture_sha256"]
    cap = yaml.safe_load(checked(fixture / "capsule.yaml", pins["capsule.yaml"]))
    golden = yaml.safe_load(checked(fixture / "golden.yaml", pins["golden.yaml"]))
    checked(fixture / "golden.npz", pins["golden.npz"])
    if golden["golden_source"] != "host_torch_eager":
        raise ValueError(
            "Expected this accepted matrix kernel's retained host-eager golden"
        )
    source = golden["oracle_provenance"]
    attrs = cap["operation"]["attributes"]
    names = source["arg_order"]
    if names != [attrs["lhs"], attrs["weight"]] or set(golden["outputs"]) != {
        attrs["out"]
    }:
        raise ValueError("Unrecognized operand or output ABI")
    if [ir.element_type(x.type) for x in block.args] != ["i8", "i8"]:
        raise ValueError("Expected two signed int8 function arguments")
    (ret,) = block.last_op.operands
    if ir.element_type(ret.type) != "i32" or len(ret.type.get_shape()) != 2:
        raise ValueError("Expected a single rank-2 i32 return")
    operands = []
    with np.load(fixture / "golden.npz", allow_pickle=False) as archive:
        for arg, name, identity in zip(
            block.args, names, record["input_sha256"], strict=True
        ):
            spec = source["inputs"][name]
            data = bytes.fromhex(spec["integer_bytes_hex"])
            x = np.frombuffer(data, dtype=np.int8).reshape(spec["shape"])
            if (
                spec["dtype"] != "i8"
                or tuple(x.shape) != arg.type.get_shape()
                or sha(data) != identity
            ):
                raise ValueError(
                    f"Original operand differs from replay or function ABI: {name}"
                )
            operands.append(x)
        output = archive[golden["outputs"][attrs["out"]]["key"]]
        expected = output.astype("<i4")
        if expected.shape != ret.type.get_shape() or not np.array_equal(
            expected, output
        ):
            raise ValueError(
                "Stored golden cannot be represented by the actual return ABI"
            )
    return operands, expected


def execute(directory, source, fixture, record, block, design, tools, headers):
    (a, b), expected = raw_witness(fixture, record, block)
    m, k = a.shape
    kk, n = b.shape
    if k != kk or expected.shape != (m, n):
        raise ValueError("Accepted product geometry differs from retained operands")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "kernel.c").write_text(source)
    assembly = []
    for name, x in [("lhs", a), ("rhs", b)]:
        (directory / f"{name}.bin").write_bytes(x.tobytes())
        assembly.append(f'.balign 64\n.global {name}\n{name}:\n.incbin "{name}.bin"')
    (directory / "inputs.S").write_text(
        ".section .rodata\n" + "\n".join(assembly) + "\n"
    )
    (directory / "main.c").write_text(f"""#include <stdint.h>
#include <stdio.h>
extern const int8_t lhs[{m}][{k}], rhs[{k}][{n}];
static _Alignas(64) int32_t output[{m}][{n}];
void run(const int8_t a[{m}][{k}], const int8_t b[{k}][{n}], int32_t c[{m}][{n}]);
int main(void) {{
    run(lhs, rhs, output);
    fputs("MERLIN_OUTPUT_BEGIN", stdout);
    if (fwrite(output, 1, sizeof output, stdout) != sizeof output) return 1;
    fputs("MERLIN_OUTPUT_END", stdout);
    return fflush(stdout) != 0;
}}
""")
    cc = [tools / "bin/riscv64-unknown-elf-gcc", "-static", "-O2", "-I", headers]
    subprocess.run([*cc, "-c", "kernel.c", "-o", "kernel.o"], cwd=directory, check=True)
    disas = subprocess.check_output(
        [tools / "bin/riscv64-unknown-elf-objdump", "-d", "kernel.o"],
        cwd=directory,
        text=True,
    )
    cmds = emitted_commands(disas, design)
    if not {"MVIN", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT"} <= set(cmds):
        raise ValueError("Compiled object lacks Gemmini matrix commands")
    subprocess.run(
        [*cc, "main.c", "inputs.S", "kernel.o", "-lm", "-o", "kernel.elf"],
        cwd=directory,
        check=True,
    )
    run = subprocess.run(
        [
            tools / "bin/spike",
            "--extension=gemmini",
            tools / "riscv64-unknown-elf/bin/pk",
            "kernel.elf",
        ],
        cwd=directory,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": str(tools / "lib")
            + os.pathsep
            + os.environ.get("LD_LIBRARY_PATH", ""),
        },
        capture_output=True,
        check=True,
        timeout=120,
    )
    prefix, marker, body = run.stdout.partition(b"MERLIN_OUTPUT_BEGIN")
    actual, suffix = body[: expected.nbytes], body[expected.nbytes :]
    end = b"MERLIN_OUTPUT_END"
    (directory / "spike.log").write_bytes(
        prefix + suffix.removeprefix(end) + run.stderr
    )
    if not marker or not suffix.startswith(end) or actual != expected.tobytes():
        raise ValueError("Spike result differs from retained golden bytes")
    (directory / "actual.bin").write_bytes(actual)
    return {
        "status": "exact",
        "command_classes": cmds,
        "operand_sha256": [sha(x.tobytes()) for x in (a, b)],
        "reference": "retained_original_host_torch_eager",
        "output_shape": list(expected.shape),
        "elements": expected.size,
        "expected_sha256": sha(expected.tobytes()),
        "actual_sha256": sha(actual),
        "kernel_source_sha256": sha(source.encode()),
        "elf_sha256": sha((directory / "kernel.elf").read_bytes()),
    }


def audit(captures, spec, out, device):
    out.mkdir(parents=True, exist_ok=True)
    design = load_design(spec)
    loader = importlib.util.spec_from_file_location("matrix_lowering", BACKEND)
    backend = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(backend)
    roster_bytes = (captures / "rows.json").read_bytes()
    roster = json.loads(roster_bytes)
    paths = {
        p.relative_to(captures).parent.as_posix()
        for p in captures.glob("*/*/forward.mlir")
    }
    required = {
        row["group"] + "/" + row["case"]
        for row in roster
        if row["model2mlir"] == "verified"
    }
    if paths != required:
        raise ValueError(
            "Available captures do not exactly match the verified frontend roster"
        )
    results = []
    for path in sorted(paths):
        case_dir = captures / path
        record = json.loads((case_dir / "replay.json").read_bytes())
        frontend = record.get("frontend", {})
        expected_sha = (
            record.get("mlir_sha256")
            or frontend.get("mlir_sha256")
            or frontend["sha256"]
        )
        text = checked(case_dir / "forward.mlir", expected_sha).decode()
        candidates = discover(design, text)
        block = ir.entry_function(ir.parse(text)).body.block
        group, name = path.split("/")
        row = {
            "case": name,
            "group": group,
            "mlir_sha256": expected_sha,
            "candidates": len(candidates["regions"]),
            "partitions": len(candidates["partitions"]),
            "partition_limit": candidates["partition_limit"],
            "complete_for_rules": candidates["complete_for_rules"],
            "abi": abi_diagnostics(block, candidates["regions"]),
            "spike": {"status": "not_run"},
        }
        try:
            kernel = backend.lower(text, design)
        except ValueError as exc:
            row.update(
                lowering="refused",
                reason=str(exc),
                diagnosis=refusal_detail(row["abi"]),
            )
        else:
            row.update(lowering="accepted")
            if device:
                campaign, tools, headers = device
                try:
                    row["spike"] = execute(
                        out / path,
                        kernel,
                        campaign / "private_corpus_input/public" / name,
                        record,
                        block,
                        design,
                        tools,
                        headers,
                    )
                except (
                    OSError,
                    KeyError,
                    ValueError,
                    subprocess.SubprocessError,
                ) as exc:
                    row["spike"] = {"status": "failed", "reason": str(exc)}
        results.append(row)
    return {
        "schema": "gemmini.campaign_lowering_audit.v1",
        "design_sha256": design.sha256,
        "backend_sha256": sha(BACKEND.read_bytes()),
        "rows_sha256": sha(roster_bytes),
        "total": len(results),
        "with_candidates": sum(bool(r["candidates"]) for r in results),
        "candidate_regions": sum(r["candidates"] for r in results),
        "capped_enumerations": sum(not r["complete_for_rules"] for r in results),
        "lowering_counts": dict(Counter(r["lowering"] for r in results)),
        "refusals": dict(
            Counter(r["reason"] for r in results if r["lowering"] == "refused")
        ),
        "spike_counts": dict(Counter(r["spike"]["status"] for r in results)),
        "compared_elements": sum(r["spike"].get("elements", 0) for r in results),
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("captures", "spec", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("campaign", "tools", "headers"):
        parser.add_argument("--" + key, type=Path)
    options = parser.parse_args()
    selected = [options.campaign, options.tools, options.headers]
    if any(selected) and not all(selected):
        parser.error("Spike replay requires --campaign, --tools and --headers together")
    report = audit(
        options.captures,
        options.spec,
        options.out,
        [p.resolve() for p in selected] if all(selected) else None,
    )
    (options.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    raise SystemExit(int(report["spike_counts"].get("failed", 0) > 0))
