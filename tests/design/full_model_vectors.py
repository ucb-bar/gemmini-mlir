"""Replay fresh deterministic PyTorch inputs against the pinned donor's interface oracle.

Run with PYTHONPATH pointing to merlin-full-model's src and packages/merlin-analysis/src.
The oracle parses each archived MLIR interface. PyTorch uses its separate group descriptor.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from full_model_replay import DeviceGroup, read_record


def check_vectors(program, catalog_sha, signatures_sha, seed, graphs=None):
    from merlin.model_check.kernel_reference import call_outputs

    oracle_sha = hashlib.sha256(
        Path(call_outputs.__code__.co_filename).read_bytes()
    ).hexdigest()
    if oracle_sha != "000ea60c731806b0f7b3a97bd1a34e16008db9d51592981919200e291f1f3e04":
        raise ValueError(
            "requires the kernel reference from merlin-full-model e7df771e8"
        )
    if graphs is not None:
        graphs.mkdir(parents=True, exist_ok=False)
    catalog = read_record(program / "catalog.json", catalog_sha)
    sidecar = read_record(program / "dev/device_signatures.json", signatures_sha)
    if set(catalog["interfaces"]) != set(sidecar.get("programs", {})):
        raise ValueError("catalog and sidecar have different symbol sets")
    rows = []
    for symbol, interface in catalog["interfaces"].items():
        digest = hashlib.sha256(interface.encode()).hexdigest()
        rng = np.random.default_rng([seed, int(digest[:16], 16)])
        definition = sidecar["programs"][symbol]
        specs = sidecar["call_buffers"][symbol]
        roles = [spec["role"] for spec in specs]
        inputs = []
        for buf in specs:
            dtype = {"i8": np.int8, "i32": np.int32}[buf["dtype"]]
            if buf["role"] == "out_0":
                value = np.zeros(buf["shape"], dtype=dtype)
            else:
                # Limit bias magnitude to keep mathematical sums exactly representable in i32.
                bound = 128 if dtype == np.int8 else 32768
                value = rng.integers(-bound, bound, buf["shape"], dtype=dtype)
            inputs.append(value)
        bias = "bias_add" in definition["entry"]["epilogue"]
        wanted = ["input_0", "weight_0", *(["bias_0"] if bias else []), "out_0"]
        if roles != wanted:
            raise ValueError(f"{symbol}: unrecognized buffer ABI")
        tensors = tuple(torch.from_numpy(a) for a in inputs[:-1])
        ep = torch.export.export(DeviceGroup(definition).eval(), tensors)
        if graphs is not None:
            (graphs / f"{symbol}.txt").write_text(str(ep) + "\n")
        actual = ep.module()(*tensors).numpy()
        (reference,) = call_outputs(interface, inputs, roles)
        if (
            actual.dtype != reference.dtype
            or actual.shape != reference.shape
            or not np.array_equal(actual, reference)
        ):
            raise AssertionError(
                f"{symbol}: PyTorch result differs from the donor interface interpreter"
            )
        rows.append(
            {
                "symbol": symbol,
                "interface_sha256": digest,
                "operation": definition["entry"]["op"],
                "epilogue": definition["entry"]["epilogue"],
                "aten": sorted(
                    {str(n.target) for n in ep.graph.nodes if n.op == "call_function"}
                ),
                "elements": int(actual.size),
                "output_sha256": hashlib.sha256(
                    np.ascontiguousarray(reference).data
                ).hexdigest(),
            }
        )
    return {
        "schema": "gemmini.full_model_generated_vectors.v1",
        "engine": "torch.export on CPU",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "seed": seed,
        "input_generator": "numpy.default_rng, seeded by seed and first 64 bits of interface SHA256",
        "oracle": "merlin.model_check.kernel_reference.call_outputs",
        "oracle_file_sha256": oracle_sha,
        "catalog_sha256": catalog_sha,
        "signatures_sha256": signatures_sha,
        "exported_programs": len(rows),
        "outputs_checked": sum(r["elements"] for r in rows),
        "symbols": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--catalog-sha", required=True)
    parser.add_argument("--signatures-sha", required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument(
        "--graphs", type=Path, help="fresh directory for readable exported graphs"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        result = check_vectors(
            args.program, args.catalog_sha, args.signatures_sha, args.seed, args.graphs
        )
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
