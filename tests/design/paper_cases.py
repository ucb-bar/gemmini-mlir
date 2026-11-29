"""Re-express the frozen Gemmini kernel study as PyTorch modules on its original ABI.

The pinned cases.json and fixtures are external evaluator inputs. Only the test
grader reads their output tensors. No binary fixture is needed to define a module.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

CASES_SHA256 = "3b75c1bed23621764cbe5e7196f4c90d91da34ab0b46f8b67de1b39f15f8336e"
DTYPES = {"i8": np.dtype("int8"), "i32": np.dtype("<i4")}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def cases(study):
    raw = (study / "cases.json").read_bytes()
    if digest(raw) != CASES_SHA256:
        raise ValueError("cases.json does not match the frozen paper study")
    return json.loads(raw)["cases"]


def pinned(path, sha256):
    raw = path.read_bytes()
    if digest(raw) != sha256:
        raise ValueError(f"fixture hash mismatch: {path}")
    return raw


class Products(torch.nn.Module):
    def __init__(self, operands, products):
        super().__init__()
        self.terms = tuple(
            (operands.index(p["lhs"]), operands.index(p["rhs"]), p["scale"])
            for p in products
        )

    def forward(self, *inputs):
        outputs = []
        for lhs, rhs, scale in self.terms:
            acc = torch.mm(inputs[lhs].int(), inputs[rhs].int())
            if scale is not None:
                if scale != 1:
                    acc = (acc.to(torch.float32) * scale).round()
                acc = acc.clamp(-128, 127).to(torch.int8)
            outputs.append(acc)
        return tuple(outputs)


class Conv(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.ci = case["ci"]
        self.co = case["co"]
        self.padding = case["padding"]

    def forward(self, image, packed_weight, bias):
        # The paper ABI presents NHWC inputs and HWIO weights reshaped to KxN.
        weight = packed_weight.reshape(3, 3, self.ci, self.co).permute(3, 2, 0, 1)
        acc = F.conv2d(
            image.permute(0, 3, 1, 2).int(), weight.int(), bias, padding=self.padding
        )
        rows = acc.permute(0, 2, 3, 1).reshape(-1, self.co)
        return (rows.clamp(-128, 127).to(torch.int8),)


def program(case):
    if case["kind"] == "conv":
        return Conv(case), ["IFM", "W", "B"], ["Y0"]
    if case["kind"] != "products":
        raise ValueError(f"unknown operation: {case['kind']}")
    terms = case["products"]
    operands = list(dict.fromkeys(p[key] for p in terms for key in ("lhs", "rhs")))
    return Products(operands, terms), operands, [p["output"] for p in terms]


def compare(case, folder, outputs, values):
    observed = {}
    for name, value in zip(outputs, values, strict=True):
        field = case["tensors"][name]
        arr = (
            value.detach().cpu().contiguous().numpy()
            if isinstance(value, torch.Tensor)
            else value
        )
        expected = pinned(folder / (name + ".bin"), field["sha256"])
        if (
            list(arr.shape) != field["shape"]
            or arr.dtype != DTYPES[field["dtype"]]
            or arr.tobytes() != expected
        ):
            raise AssertionError(
                f"{case['case_id']}/{name}: dtype, shape or values differ"
            )
        observed[name] = field["sha256"]
    return observed


def replay(study, case, out, design, *, native=False):
    from m2m import convert

    from merlin.compiler.global_opt import discover

    folder = study / "fixtures" / case["case_id"]
    interface = pinned(folder / "input.mlir", case["interface_sha256"])
    model, operands, outputs = program(case)
    if set(outputs) != {k for k, v in case["tensors"].items() if v["role"] == "output"}:
        raise ValueError("program must return every declared output")
    inputs = []
    for name in operands:
        field = case["tensors"][name]
        raw = pinned(folder / (name + ".bin"), field["sha256"])
        array = np.frombuffer(raw, dtype=DTYPES[field["dtype"]]).reshape(field["shape"])
        inputs.append(torch.from_numpy(array.copy()))
    with torch.no_grad():
        eager = compare(case, folder, outputs, model(*inputs))
        result = convert(model, tuple(inputs))
        result.module.verify()
        if result.opaque_calls:
            raise ValueError(f"opaque calls: {result.opaque_calls}")
        exported = compare(
            case, folder, outputs, result.exported_program.module()(*inputs)
        )
    candidates = discover(design, result.mlir_text)
    out.mkdir(parents=True, exist_ok=False)
    (out / "input.mlir").write_bytes(interface)
    (out / "forward.mlir").write_text(result.mlir_text)
    (out / "forward.py").write_text(result.exported_program.graph_module.code)
    (out / "regions.json").write_text(json.dumps(candidates, indent=2))
    report = {
        "case_id": case["case_id"],
        "family": case["family"],
        "kind": case["kind"],
        "interface_sha256": case["interface_sha256"],
        "inputs": {name: case["tensors"][name]["sha256"] for name in operands},
        "outputs": outputs,
        "eager_exact": eager,
        "exported_exact": exported,
        "original_overloads": sorted(
            {s["overload"] for s in result.original_aten_sites}
        ),
        "mlir_sha256": digest(result.mlir_text.encode()),
        "mlir_verified": True,
        "candidates": len(candidates["regions"]),
    }
    if native:
        from merlin.verification.native import compile_program, execute

        compiled = compile_program(result.mlir_text, out / "native")
        actual, _ = execute(
            compiled, [arg.value.numpy() for arg in result.arguments], repeats=1
        )
        report["native_host_exact"] = compare(case, folder, outputs, actual)
        report["host_compiler"] = compiled["tools"]
    (out / "result.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    from merlin.contracts import load_design

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--spec", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--case", action="append")
    cli.add_argument(
        "--native", action="store_true", help="also grade the compiled host MLIR"
    )
    args = cli.parse_args()
    design = load_design(args.spec)
    catalog = cases(args.study)
    selected = set(args.case or (c["case_id"] for c in catalog))
    if selected - {c["case_id"] for c in catalog}:
        cli.error("unknown paper case")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    reports = [
        replay(args.study, case, args.out / case["case_id"], design, native=args.native)
        for case in catalog
        if case["case_id"] in selected
    ]
    summary = {
        "cases_sha256": CASES_SHA256,
        "design_sha256": design.sha256,
        "torch": str(torch.__version__),
        "cases": len(reports),
        "outputs": sum(len(r["outputs"]) for r in reports),
        "native_host_cases": sum("native_host_exact" in r for r in reports),
        "families": dict(collections.Counter(r["family"] for r in reports)),
        "case_reports": [r["case_id"] + "/result.json" for r in reports],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "case_reports"}))


if __name__ == "__main__":
    main()
