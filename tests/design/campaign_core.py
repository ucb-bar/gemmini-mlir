"""PyTorch replay of the integer layer obligations in the October frozen campaign."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

ROSTER_SHA = "74465b1ebd799719eb8c05b1a28cda36fb678e4e6e9971d3e1db9c935df11009"
STIMULUS_SHA = "ecec30fd7df8bafd49fb65e2e531aa37e41f14cebead03b1eec88916649e5706"
DTYPES = {"i8": torch.int8, "i32": torch.int32}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture_hashes(folder):
    names = (
        "capsule.yaml",
        "golden.yaml",
        "golden.npz",
        "capsule.interface.mlir",
        "capsule.pytorch.py",
    )
    return {
        name: digest((folder / name).read_bytes())
        for name in names
        if (folder / name).is_file()
    }


def pad_hw(value, padding, pad_value=0):
    if not any(padding):
        return value
    top, bottom, left, right = padding
    return F.pad(value, (left, right, top, bottom), value=pad_value)


def readout(value, attrs, inputs):
    for stage in attrs.get("epilogue", ()):
        if stage == "bias_add":
            value = value + inputs[attrs["bias"]].int()
        elif stage == "acc_scale":
            if "acc_scale_by_column" in attrs:
                scale = torch.tensor(attrs["acc_scale_by_column"], dtype=torch.float32)
            else:
                scale = attrs["acc_scale"]
            value = torch.round(value.float() * scale)
        elif stage == "requant":
            shift = attrs["requant_shift"]
            if shift > 0:
                value = (value + (1 << (shift - 1))) >> shift
        elif stage == "relu":
            value = torch.relu(value)
        elif stage == "maxpool":
            channels = value.shape[-1]
            image = value.reshape(1, *attrs["pool_in_dims"], channels).permute(
                0, 3, 1, 2
            )
            # Saturation is monotone, and all i8 values are exact in float32.
            if attrs["output_dtype"] != "i8":
                raise ValueError("expected an i8 pooling readout")
            image = pad_hw(image.clamp(-128, 127).float(), attrs["pool_padding"], -128)
            pooled = F.max_pool2d(image, attrs["pool_size"], attrs["pool_stride"])
            value = pooled.permute(0, 2, 3, 1).reshape(-1, channels)
        else:
            raise ValueError(f"unknown epilogue {stage}")
    dtype = DTYPES[attrs["output_dtype"]]
    if dtype == torch.int8:
        value = value.clamp(-128, 127)
    return value.to(dtype)


def product(attrs, inputs):
    return torch.matmul(inputs[attrs["lhs"]].int(), inputs[attrs["weight"]].int())


class IntegerLayer(torch.nn.Module):
    """Lower the capsule's operation and operand bindings to PyTorch primitives."""

    def __init__(self, spec):
        super().__init__()
        self.names = tuple(t["name"] for t in spec["inputs"])
        self.operation = spec["operation"]["op"]
        self.attrs = spec["operation"]["attributes"]

    def forward(self, *args):
        tensors = dict(zip(self.names, args, strict=True))
        a = self.attrs
        prelude = {}
        if "prelude" in a:
            p = a["prelude"]
            prelude[p["out"]] = readout(product(p, tensors), p, tensors)
        if self.operation == "component_program":
            program = a["program"]
            for node in program["nodes"]:
                vals = [tensors[n] for n in node["inputs"]]
                if node["op"] == "matmul":
                    result = torch.matmul(vals[0].int(), vals[1].int())
                elif node["op"] == "reshape":
                    result = vals[0].reshape(node["shape"])
                else:
                    raise ValueError(f"unknown component {node['op']}")
                tensors[node["name"]] = result
            return {out["name"]: tensors[out["value"]] for out in program["outputs"]}
        if self.operation == "resident_reuse":
            return {
                m["out"]: readout(
                    product({**m, "weight": a["weight"]}, tensors), m, tensors
                )
                for m in a["matmuls"]
            }
        if self.operation in ("matmul", "gemv_batched"):
            value = product(a, tensors)
        elif self.operation == "conv2d":
            weight = tensors[a["weight"]]
            cout = weight.shape[-1]
            weight = weight.reshape(a["kh"], a["kw"], a["ci"], cout).permute(3, 2, 0, 1)
            image = pad_hw(tensors[a["ifm"]].permute(0, 3, 1, 2).int(), a["padding"])
            conv = F.conv2d(
                image, weight.int(), stride=a["stride"], dilation=a["dilation"]
            )
            value = conv.permute(0, 2, 3, 1).reshape(-1, cout)
        elif self.operation == "movement":
            value = tensors[a["src"]].clone()
        elif self.operation == "residual_add":
            lhs = tensors[a["lhs"]].float() * a["lhs_scale"]
            rhs = tensors[a["rhs"]].float() * a["rhs_scale"]
            value = torch.round(lhs + rhs)
        else:
            raise ValueError(f"unknown layer operation {self.operation}")
        return {**prelude, a["out"]: readout(value, a, tensors)}


def stored_array(ref, archive):
    if isinstance(ref, list):
        return np.asarray(ref)
    if ref["$array"] != "golden.npz":
        raise ValueError("unexpected external golden")
    array = archive[ref["key"]]
    header = f"{array.dtype.str}|{list(array.shape)}|".encode()
    if (
        array.dtype.str != ref["dtype"]
        or list(array.shape) != ref["shape"]
        or digest(header + array.tobytes()) != ref["sha256"]
    ):
        raise ValueError(f"corrupt golden array {ref['key']}")
    return array


def input_tensor(field, spec, fill):
    shape, name = tuple(field["shape"]), field["name"]
    dtype = DTYPES[field["dtype"]]
    for pattern in spec.get("input_palette", {}).get("inputs", []):
        if name == pattern["name"]:
            axis = pattern["axis"]
            values = torch.tensor(pattern["values"], dtype=dtype)
            if axis == "linear":
                positions = torch.arange(math.prod(shape)) + pattern["offset"]
                return values[positions % len(values)].reshape(shape)
            index = torch.arange(shape[axis]) + pattern["offset"]
            dims = [1] * len(shape)
            dims[axis] = shape[axis]
            return values[index % len(values)].reshape(dims).expand(shape).contiguous()
    lo, hi = spec.get("stimulus_range", (0, 3))
    return torch.tensor(fill(name, shape, lo, hi), dtype=dtype).reshape(shape)


def check(actual, golden, archive, spec):
    if set(actual) != set(golden["outputs"]):
        raise AssertionError("output names differ")
    attrs = spec["operation"]["attributes"]
    # Reuse and prelude capsules have independently typed outputs.
    fields = list(attrs.get("matmuls", [])) + [attrs.get("prelude", {}), attrs]
    dtypes = {
        a["out"]: DTYPES[a["output_dtype"]] for a in fields if "output_dtype" in a
    }
    checks = {}
    for name, ref in golden["outputs"].items():
        expected = stored_array(ref, archive)
        target = actual[name]
        if target.dtype != dtypes.get(name, DTYPES[spec["numeric_policy"]["dtype"]]):
            raise AssertionError(f"{name}: output dtype differs from declared type")
        if tuple(target.shape) != expected.shape:
            raise AssertionError(
                f"{name}: output shape {tuple(target.shape)} != {expected.shape}"
            )
        error = np.abs(target.detach().numpy().astype(np.int64) - expected)
        maximum = int(error.max(initial=0))
        policy = spec["numeric_policy"]
        bound = policy["atol"] if policy["compare"] == "bounded_int" else 0
        if maximum > bound:
            raise AssertionError(f"{name}: maximum error {maximum} exceeds {bound}")
        checks[name] = {
            "shape": list(expected.shape),
            "dtype": str(target.dtype),
            "elements": expected.size,
            "max_abs_error": maximum,
            "atol": bound,
        }
    return checks


def replay(
    folder,
    out,
    fill,
    backend_python,
    compiler,
    *,
    mlir=False,
    native=False,
    refusal_reason="no exact integer-shift requant",
):
    spec = yaml.safe_load((folder / "capsule.yaml").read_bytes())
    golden = yaml.safe_load((folder / "golden.yaml").read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    provenance = golden.get("oracle_provenance", {})
    source_path = folder / "capsule.pytorch.py"
    with np.load(folder / "golden.npz", allow_pickle=False) as archive:
        if source_path.is_file():
            # Use the original source and verify RNG stability against saved operand bytes.
            module_name = f"campaign_source_{folder.name}"
            module_spec = importlib.util.spec_from_file_location(
                module_name, source_path
            )
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[module_name] = module
            module_spec.loader.exec_module(module)
            model, args = module.get_model_and_inputs()
            for name, tensor in zip(provenance["arg_order"], args, strict=True):
                saved = provenance["inputs"][name]
                if (
                    tensor.dtype != DTYPES[saved["dtype"]]
                    or list(tensor.shape) != saved["shape"]
                    or tensor.numpy().tobytes().hex() != saved["integer_bytes_hex"]
                ):
                    raise AssertionError(
                        f"{name}: source stimulus differs from archived bytes"
                    )
            path = "archived PyTorch source"
        else:
            model = IntegerLayer(spec)
            args = tuple(input_tensor(t, spec, fill) for t in spec["inputs"])
            path = "PyTorch from capsule operation"
        model.eval()
        graph = torch.export.export(model, tuple(args), strict=True)
        (out / "aten.txt").write_text(graph.graph_module.code)
        checks = {}
        conversion = {}
        for engine, operation in (("eager", model), ("export", graph.module())):
            result = operation(*args)
            if isinstance(result, torch.Tensor):
                result = {spec["operation"]["attributes"]["out"]: result}
            checks[engine] = check(result, golden, archive, spec)
        if mlir or native:
            from m2m import convert

            converted = convert(model, tuple(args))
            converted.module.verify()
            (out / "forward.mlir").write_text(converted.mlir_text)
            conversion = {
                "opaque_calls": list(converted.opaque_calls),
                "mlir_sha256": digest(converted.mlir_text.encode()),
            }
            result = converted.exported_program.module()(*args)
            if isinstance(result, torch.Tensor):
                result = {spec["operation"]["attributes"]["out"]: result}
            checks["frontend_export"] = check(result, golden, archive, spec)
            if conversion["opaque_calls"]:
                raise AssertionError(f"opaque calls: {conversion['opaque_calls']}")
            if native:
                from merlin.verification.native import compile_program, execute

                compiled = compile_program(converted.mlir_text, out / "native")
                values, _ = execute(
                    compiled, [v.value.numpy() for v in converted.arguments], repeats=1
                )
                host = {
                    name: torch.from_numpy(v)
                    for name, v in zip(result, values, strict=True)
                }
                checks["native_host"] = check(host, golden, archive, spec)
    report = {
        "frontend": conversion,
        "historical_obligation": folder.name,
        "group": "core",
        "scope": path,
        "pytorch_status": "passed",
        "source": str(folder),
        "checks": checks,
        "input_sha256": [digest(t.numpy().tobytes()) for t in args],
        "fixture_sha256": fixture_hashes(folder),
    }
    if spec["expected"].get("outcome") == "refuse":
        dest = (out / "refusal.json").resolve()
        subprocess.run(
            [
                backend_python,
                compiler,
                folder / "capsule.interface.mlir",
                f"--emit-command-buffer={dest}",
            ],
            check=True,
            cwd=out,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        buffer = json.loads(dest.read_bytes())
        if (
            buffer["commands"]
            or buffer["declined"]["op"] != "requant"
            or refusal_reason not in buffer["declined"]["reason"]
        ):
            raise AssertionError("frozen backend did not issue expected refusal")
        report["frozen_compiler_refusal"] = buffer["declined"]
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def frozen_cases(campaign, framework):
    roster = (campaign / "joint_final_coverage/coverage.json").read_bytes()
    stimulus = framework / "src/merlin/common/stimulus.py"
    if digest(roster) != ROSTER_SHA or digest(stimulus.read_bytes()) != STIMULUS_SHA:
        raise ValueError("campaign roster or stimulus differs from pinned revision")
    fill = runpy.run_path(str(stimulus))["fill"]
    obligations = json.loads(roster)["groups"]["core"]["obligations"]
    cases = [
        name
        for name in obligations
        if name.startswith(("G_", "MF_", "SY_"))
        and not name.startswith(("SY_source_", "SY_micro_model"))
    ]
    public = campaign / "private_corpus_input/public"
    manifest = {name: fixture_hashes(public / name) for name in cases}
    fingerprint = digest(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    )
    if (
        fingerprint
        != "ead573b2f04ccf045aeb4cbb1f0a3877da5ce386c8505b61aaa7be9155351b0e"
    ):
        raise ValueError("integer fixture corpus differs from the frozen campaign")
    return cases, fill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--backend-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--mlir", action="store_true")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cases, fill = frozen_cases(campaign, args.framework)
    rows = []
    for name in cases:
        if args.case and name not in args.case:
            continue
        try:
            row = replay(
                campaign / "private_corpus_input/public" / name,
                args.out / name,
                fill,
                args.backend_python.absolute(),
                campaign / "joint_frozen_submission/compiler.py",
                mlir=args.mlir,
                native=args.native,
            )
        except Exception as exc:
            raise RuntimeError(f"{name}: {exc}") from exc
        rows.append(row)
    if len(rows) != (len(set(args.case)) if args.case else 88):
        raise ValueError("incomplete selection")
    (args.out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        f"{len(rows)} integer layer obligations passed eager and strict export checks"
    )


if __name__ == "__main__":
    main()
