"""Extract and replay representative signed-matmul → float-cast sections of an app capture."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from m2m import convert
from xdsl.ir.affine import AffineMap

from merlin.api import load_bundle
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.grading.qualify import choose, sites
from merlin.verification import reference
from merlin.verification.numerical import load_program


class ProductCast(torch.nn.Module):
    def forward(self, lhs, rhs):
        product = torch.ops.aten._int_mm.default(lhs, rhs)
        return product, product.float()


def cast_reader(dot, operation):
    """Recognize the direct pointwise signed i32 -> f32 conversion by its IR semantics."""
    if operation.name != "linalg.generic" or tuple(operation.inputs) != (
        dot.results[0],
    ):
        return False
    if (
        len(operation.results) != 1
        or ir.element_type(operation.results[0].type) != "f32"
    ):
        return False
    rank = len(dot.results[0].type.get_shape())
    block = operation.body.block
    body = list(block.ops)
    return (
        operation.results[0].type.get_shape() == dot.results[0].type.get_shape()
        and all(m.data == AffineMap.identity(rank) for m in operation.indexing_maps)
        and all(i.data.value == "parallel" for i in operation.iterator_types)
        and [op.name for op in body] == ["arith.sitofp", "linalg.yield"]
        and tuple(body[0].operands) == (block.args[0],)
        and tuple(body[1].operands) == (body[0].results[0],)
    )


def grade(folder):
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        args = tuple(torch.from_numpy(data[name]) for name in ("lhs", "rhs"))
        expected = [torch.from_numpy(data[name]) for name in ("product", "cast")]
    model = ProductCast()
    converted = convert(model, args)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError(f"opaque conversion: {converted.opaque_calls}")
    for stage in (model, converted.exported_program.module()):
        for actual, wanted in zip(stage(*args), expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    outputs = reference.evaluate(
        reference.parse(converted.mlir_text), [arg.numpy() for arg in args]
    )
    for actual, wanted in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted.numpy(), strict=True)
    return converted


def extract(spec, study, phase, count, seed, max_macs, out):
    design = load_design(spec)
    receipt = json.loads((study / "study.json").read_bytes())
    if receipt["design_sha256"] != design.sha256:
        raise ValueError("study design differs from requested design")
    workload = next(
        (w for w in design.application["workloads"] if w["id"] == receipt["workload"]),
        None,
    )
    if workload is None or phase not in workload["phases"]:
        raise ValueError("phase is absent from this application")
    program = workload.get("capture_phases", {}).get(phase, phase)
    bundle = load_bundle(study / "bundle")
    fingerprint = hashlib.sha256((bundle.path / "bundle.json").read_bytes()).hexdigest()
    if (
        fingerprint != receipt["bundle_sha256"]
        or bundle.workload != workload["capture"]
        or program not in {p.name for p in bundle.programs}
    ):
        raise ValueError("capture differs from application study")
    source = (study / program / "prepared.mlir").read_bytes()
    prepared_sha = hashlib.sha256(source).hexdigest()
    if prepared_sha != receipt["programs"][program]["prepared_sha256"]:
        raise ValueError("prepared phase differs from application study")
    module = reference.parse(source.decode())
    module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    indices = {op: i for i, op in enumerate(ops)}
    dots = sites(module, program)
    ends = {}
    eligible = []
    for site in dots:
        dot = ops[site.index]
        casts = [
            u.operation for u in dot.results[0].uses if cast_reader(dot, u.operation)
        ]
        if casts:
            ends[site.index] = min(indices[c] for c in casts)
            eligible.append(site)
    if count < 1 or max_macs < 1:
        raise ValueError("count and max-macs must be positive")
    chosen, _ = choose(eligible, count, seed, max_macs)
    if not chosen:
        raise ValueError("no supported connected section within the MAC limit")
    selected = {s.index for s in chosen}
    cast_indices = {ends[i] for i in selected}
    values = {}

    def observe(op, index, results, env):
        if index in selected:
            values[index] = [np.array(env[id(v)], copy=True) for v in op.inputs] + [
                np.array(results[0], copy=True)
            ]
        if index in cast_indices:
            values[index] = np.array(results[0], copy=True)

    data = load_program(bundle.path, program, io_only=True)
    reference.evaluate(module, data.arguments, substitute=observe)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "sections"
        root.mkdir()
        for s in chosen:
            end = ends[s.index]
            folder = root / f"op-{s.index}"
            folder.mkdir()
            lhs, rhs, product = values[s.index]
            np.savez_compressed(
                folder / "tensors.npz",
                lhs=lhs,
                rhs=rhs,
                product=product,
                cast=values[end],
            )
            converted = grade(folder)
            (folder / "aten.py").write_text(
                converted.exported_program.graph_module.code
            )
            (folder / "forward.mlir").write_text(converted.mlir_text)
            exported = folder / "program.pt2"
            torch.export.save(converted.exported_program, exported)
            rows.append(
                {
                    "directory": folder.name,
                    "product_region": s.region,
                    "phase_op_indices": [s.index, end],
                    "shape_mkn": s.shape,
                    "aten_sites": [
                        [
                            a.data
                            for a in ops[i].attributes.get("prov.original_sites", ())
                        ]
                        for i in (s.index, end)
                    ],
                    "npz_sha256": hashlib.sha256(
                        (folder / "tensors.npz").read_bytes()
                    ).hexdigest(),
                    "export_sha256": hashlib.sha256(exported.read_bytes()).hexdigest(),
                    "checked_elements": product.size + values[end].size,
                }
            )
        result = {
            "workload": workload["id"],
            "phase": phase,
            "program": program,
            "design_sha256": design.sha256,
            "bundle_sha256": fingerprint,
            "prepared_sha256": prepared_sha,
            "inputs": bundle.manifest["workload"],
            "selection": "seeded, distinct M/K/N first, among rank-2 signed products with a direct f32 cast",
            "sites": len(dots),
            "sites_with_cast": len(eligible),
            "within_budget": sum(
                len(s.shape) == 3 and s.macs <= max_macs for s in eligible
            ),
            "seed": seed,
            "max_macs": max_macs,
            "sections": rows,
            "reference": "parent prepared MLIR on stored bundle arguments",
            "checks": [
                "PyTorch eager exact",
                "exported PyTorch exact",
                "model2MLIR verified and interpreted exact, zero opaque calls",
            ],
        }
        (root / "sections.json").write_text(json.dumps(result, indent=2) + "\n")
        (root / "test_sections.py").write_bytes(Path(__file__).with_name("workload_section_replay.py").read_bytes())
        root.rename(out)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("spec", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("phase")
    cli.add_argument("out", type=Path)
    cli.add_argument("--count", type=int, default=3)
    cli.add_argument("--max-macs", type=int, default=1 << 27)
    cli.add_argument("--seed", type=int, default=1)
    args = cli.parse_args()
    print(
        json.dumps(
            extract(
                args.spec,
                args.study,
                args.phase,
                args.count,
                args.seed,
                args.max_macs,
                args.out,
            ),
            indent=2,
        )
    )
