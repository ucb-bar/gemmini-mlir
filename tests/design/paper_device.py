"""Lower frozen-paper PyTorch captures and compare Spike outputs with the original bytes."""

import argparse
import importlib.util
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paper_cases import CASES_SHA256, cases, digest, pinned

from merlin.contracts import load_design
from merlin.contracts.isa import decode

BACKEND = (
    Path(__file__).resolve().parents[2] / "conversion/input_to_matrix/raw_matmul.py"
)


def emitted_commands(disassembly, design):
    commands = set()
    for line in disassembly.splitlines():
        fields = line.split()
        if len(fields) < 2 or not fields[0].endswith(":") or len(fields[1]) != 8:
            continue
        try:
            mode, _ = decode(design.isa["instructions"], int(fields[1], 16))
        except ValueError:
            continue
        commands.add(mode)
    return sorted(commands)


def run_case(case, args, design, lower):
    name = case["case_id"]
    capture = args.captures / name
    fixture = args.study / "fixtures" / name
    record = json.loads((capture / "result.json").read_text())
    source = pinned(capture / "forward.mlir", record["mlir_sha256"]).decode()
    interface = pinned(fixture / "input.mlir", case["interface_sha256"])
    if (
        record["case_id"] != name
        or record["interface_sha256"] != digest(interface)
        or not record["mlir_verified"]
        or (capture / "input.mlir").read_bytes() != interface
    ):
        raise ValueError(f"{name}: paper interface or capture identity differs")
    row = {
        "case_id": name,
        "family": case["family"],
        "mlir_sha256": record["mlir_sha256"],
        "interface_sha256": case["interface_sha256"],
    }
    directory = args.out / name
    directory.mkdir()
    products = case.get("products", [])
    raw_product = len(products) == 1 and products[0]["scale"] is None
    try:
        kernel = lower(source, design)
    except ValueError as exc:
        if raw_product:
            raise AssertionError(
                f"{name}: expected raw matrix lowering failed"
            ) from exc
        row.update(status="backend_refused", reason=str(exc))
    else:
        if not raw_product:
            raise ValueError(f"{name}: accepted kernel needs an additional grading ABI")
        product = products[0]
        lhs, rhs, output = (product[key] for key in ("lhs", "rhs", "output"))
        operands = [lhs, rhs]
        if list(record["inputs"]) != operands or record["outputs"] != [output]:
            raise ValueError(f"{name}: capture ABI differs from frozen product")
        fields = case["tensors"]
        m, k = fields[lhs]["shape"]
        depth, n = fields[rhs]["shape"]
        if (
            k != depth
            or fields[output]["shape"] != [m, n]
            or fields[output]["dtype"] != "i32"
        ):
            raise ValueError(f"{name}: invalid raw product geometry")
        (directory / "kernel.c").write_text(kernel)
        for key, local in zip(operands, ["lhs", "rhs"], strict=True):
            if (
                fields[key]["dtype"] != "i8"
                or record["inputs"][key] != fields[key]["sha256"]
            ):
                raise ValueError(f"{name}: input format or digest differs")
            (directory / (local + ".bin")).write_bytes(
                pinned(fixture / (key + ".bin"), fields[key]["sha256"])
            )
        (directory / "inputs.S").write_text(
            '.section .rodata\n.balign 64\n.global lhs\nlhs:\n.incbin "lhs.bin"\n'
            '.balign 64\n.global rhs\nrhs:\n.incbin "rhs.bin"\n'
        )
        (directory / "grader.c").write_text(f"""#include <stdint.h>
#include <stdio.h>
extern const int8_t lhs[{m}][{k}], rhs[{k}][{n}];
static _Alignas(64) int32_t dst[{m}][{n}];
void run(const int8_t a[{m}][{k}], const int8_t b[{k}][{n}], int32_t c[{m}][{n}]);
int main(void) {{
    run(lhs, rhs, dst);
    fputs("MERLIN_OUTPUT_BEGIN", stdout);
    if (fwrite(dst, 1, sizeof dst, stdout) != sizeof dst) return 1;
    fputs("MERLIN_OUTPUT_END", stdout);
    return fflush(stdout) != 0;
}}
""")
        cc = [
            args.tools / "bin/riscv64-unknown-elf-gcc",
            "-static",
            "-O2",
            "-I",
            args.headers,
        ]
        subprocess.run(
            [*cc, "-c", "kernel.c", "-o", "kernel.o"], cwd=directory, check=True
        )
        disasm = subprocess.check_output(
            [args.tools / "bin/riscv64-unknown-elf-objdump", "-d", "kernel.o"],
            cwd=directory,
            text=True,
        )
        ops = emitted_commands(disasm, design)
        if not {"MVIN", "PRELOAD", "COMPUTE_PRELOADED", "MVOUT"} <= set(ops):
            raise ValueError(
                f"{name}: kernel object lacks required Gemmini instructions"
            )
        subprocess.run(
            [*cc, "inputs.S", "grader.c", "kernel.o", "-lm", "-o", "run"],
            cwd=directory,
            check=True,
        )
        tool_env = dict(
            os.environ,
            LD_LIBRARY_PATH=os.pathsep.join(
                [str(args.tools / "lib"), os.environ.get("LD_LIBRARY_PATH", "")]
            ),
        )
        executed = subprocess.run(
            [
                args.tools / "bin/spike",
                "--extension=gemmini",
                args.tools / "riscv64-unknown-elf/bin/pk",
                "run",
            ],
            capture_output=True,
            check=False,
            env=tool_env,
            cwd=directory,
            timeout=args.timeout,
        )
        banner, start, payload = executed.stdout.partition(b"MERLIN_OUTPUT_BEGIN")
        actual, suffix = payload[: 4 * m * n], payload[4 * m * n :]
        end = b"MERLIN_OUTPUT_END"
        (directory / "spike.log").write_bytes(
            banner + suffix.removeprefix(end) + executed.stderr
        )
        executed.check_returncode()
        if not start or not suffix.startswith(end):
            raise ValueError(f"{name}: missing or truncated simulator output")
        (directory / "actual.bin").write_bytes(actual)
        expected = pinned(fixture / (output + ".bin"), fields[output]["sha256"])
        if len(actual) != 4 * m * n or actual != expected:
            raise AssertionError(f"{name}: Spike output differs from the frozen output")
        row.update(
            status="spike_exact",
            engine="spike",
            inputs=record["inputs"],
            output=output,
            shape=[m, n],
            dtype="i32",
            elements=m * n,
            expected_sha256=fields[output]["sha256"],
            actual_sha256=digest(actual),
            commands=ops,
            object_sha256=digest((directory / "kernel.o").read_bytes()),
            elf_sha256=digest((directory / "run").read_bytes()),
        )
    (directory / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--captures", type=Path, required=True)
    cli.add_argument("--spec", type=Path, required=True)
    cli.add_argument(
        "--tools", type=Path, required=True, help="RISC-V tools with Spike, pk and GCC"
    )
    cli.add_argument(
        "--headers", type=Path, required=True, help="gemmini-rocc-tests root"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--case", action="append", help="select individual frozen case IDs"
    )
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument(
        "--timeout", type=int, default=900, help="seconds per Spike execution"
    )
    args = cli.parse_args()
    args.tools, args.headers = args.tools.resolve(), args.headers.resolve()
    design = load_design(args.spec)
    spec = importlib.util.spec_from_file_location("raw_matmul", BACKEND)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    catalog = cases(args.study)
    if args.case:
        chosen = set(args.case)
        catalog = [case for case in catalog if case["case_id"] in chosen]
        if len(catalog) != len(chosen):
            cli.error("unknown paper case")
    args.out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(
            pool.map(lambda case: run_case(case, args, design, backend.lower), catalog)
        )
    summary = {
        "cases_sha256": CASES_SHA256,
        "design_sha256": design.sha256,
        "backend_sha256": digest(BACKEND.read_bytes()),
        "counts": dict(Counter(r["status"] for r in rows)),
        "compared_elements": sum(r.get("elements", 0) for r in rows),
        "cases": [row["case_id"] + "/result.json" for row in rows],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}))


if __name__ == "__main__":
    main()
