"""Rebuild frozen campaign chains and calibration operations in PyTorch.

The model takes the declared public operands. The grader binds the exact input
bytes embedded in the historical executable harness and separately opens the
historical mathematical oracle. Run with --run <cca run> --out <directory>.
"""

import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

STORAGE = {"i8": np.dtype("i1"), "i32": np.dtype("<i4")}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def mm(lhs, rhs):
    return torch.mm(lhs.to(torch.int32), rhs.to(torch.int32))


def narrow(value, scale=1.0, relu=False):
    if scale != 1.0:
        value = (value.to(torch.float32) * scale).round()
    return value.clamp(0 if relu else -128, 127).to(torch.int8)


class FusedCapsule(torch.nn.Module):
    """Represent the dataflow and readout boundaries declared in capsule.yaml."""

    def __init__(self, capsule):
        super().__init__()
        self.operands = tuple(s["name"] for s in capsule["inputs"])
        self.op = capsule["operation"]["op"]
        self.a = capsule["operation"]["attributes"]

    def forward(self, *args):
        env = dict(zip(self.operands, args, strict=True))
        a = self.a
        if self.op == "component_program":
            program = a["program"]
            for node in program["nodes"]:
                if node["op"] != "matmul":
                    raise ValueError(f"unsupported component node {node['op']}")
                lhs, rhs = node["inputs"]
                env[node["name"]] = mm(env[lhs], env[rhs])
            return {out["name"]: env[out["value"]] for out in program["outputs"]}
        if self.op in ("matmul", "resident_reuse"):
            outputs = {}
            for term in a.get("matmuls", [a]):
                if term["epilogue"] or term["output_dtype"] != "i32":
                    raise ValueError("calibration product requires a raw i32 readout")
                outputs[term["out"]] = mm(env[term["lhs"]], env[a["weight"]])
            return outputs
        if self.op == "residual_seam":
            acc = mm(env[a["lhs"]], env[a["weight"]])
            mid = narrow(acc, a["acc_scale"])
            out = self.residual(mid, env[a["rhs"]])
            return {a["out"]: out}
        if self.op == "sibling_feed":
            gate = narrow(mm(env[a["lhs"]], env[a["gate_weight"]]), a["gate_acc_scale"])
            up = narrow(mm(env[a["lhs"]], env[a["up_weight"]]), a["up_acc_scale"])
            merged = self.residual(gate, up)
            return {a["out"]: mm(merged, env[a["down_weight"]])}
        if self.op == "conv2d":
            return {a["out"]: self.conv(env)}
        raise ValueError(f"unsupported capsule operation {self.op}")

    def residual(self, lhs, rhs):
        a = self.a
        if a["lhs_scale"] != 1.0 or a["rhs_scale"] != 1.0:
            raise ValueError("this campaign residual requires identity input scales")
        return narrow(lhs.int() + rhs.int(), relu="relu" in a["add_epilogue"])

    def conv(self, env):
        a = self.a
        packed = env[a["weight"]]
        co = packed.shape[-1]
        weight = packed.reshape(a["kh"], a["kw"], a["ci"], co).permute(3, 2, 0, 1)
        image = env[a["ifm"]].permute(0, 3, 1, 2).int()
        top, bottom, left, right = a["padding"]
        if top != bottom or left != right or a["layout"] != "nhwc":
            raise ValueError("expected symmetric NHWC campaign convolution")
        acc = F.conv2d(
            image,
            weight.int(),
            env.get(a.get("bias")),
            a["stride"],
            (top, left),
            a["dilation"],
        )
        if a["output_dtype"] == "i8":
            acc = narrow(acc, a["acc_scale"], "relu" in a["epilogue"])
        if "maxpool" in a["epilogue"]:
            pt, pb, pl, pr = a["pool_padding"]
            if pt != pb or pl != pr or a["pool_pad_value"] != -128:
                raise ValueError("expected symmetric minimum-int8 pool padding")
            # Every i8 value and its order are represented exactly in f32.
            # model2MLIR lowers the value-only floating-point pooling overload.
            acc = F.max_pool2d(
                acc.float(), a["pool_size"], a["pool_stride"], (pt, pl)
            ).to(torch.int8)
        return acc.permute(0, 2, 3, 1).reshape(-1, co)


def original_inputs(build, capsule, command):
    raw = (build / "harness.c").read_bytes()
    if (
        digest(raw)
        != json.loads((build / "readback_build.json").read_bytes())["harness_sha256"]
    ):
        raise ValueError("harness differs from the recorded build")
    args = command["kernel_abi"]["args"]
    call = re.search(rb"^  kernel_entry\(([^)]*)\);", raw, re.MULTILINE)[1]
    slots = dict(zip((arg["tensor"] for arg in args), call.split(b", "), strict=True))
    declarations = dict(
        re.findall(
            rb"^static unsigned char (tensor_\d+)\[\d+\] __attribute__\(\(aligned\(64\)\)\)=\{([^}]*)\};",
            raw,
            re.MULTILINE,
        )
    )
    inputs = []
    for spec in capsule["inputs"]:
        name = spec["name"]
        field = command["tensors"][name]
        if (field["shape"], field["dtype"]) != (spec["shape"], spec["dtype"]):
            raise ValueError(f"harness input ABI differs for {name}")
        initializer = declarations[slots[name]]
        if not re.fullmatch(rb"0x[\da-fA-F]{2}(,0x[\da-fA-F]{2})*", initializer):
            raise ValueError(f"missing explicit tensor byte initializer for {name}")
        data = bytes.fromhex(
            initializer.replace(b"0x", b"").replace(b",", b" ").decode()
        )
        array = np.frombuffer(data, dtype=STORAGE[field["dtype"]]).reshape(
            field["shape"]
        )
        inputs.append(torch.from_numpy(array.copy()))
    return tuple(inputs)


def archived_outputs(fixture, build, historical, run):
    """Use the mathematical fixture or the retained calibration Spike console."""
    if (fixture / "golden.yaml").exists():
        meta = fixture / "golden.yaml"
        npz = fixture / "golden.npz"
        document = yaml.safe_load(meta.read_bytes())
        results = {}
        with np.load(npz, allow_pickle=False) as archive:
            for name, ref in document["outputs"].items():
                array = archive[ref["key"]]
                header = f"{array.dtype.str}|{list(array.shape)}|".encode()
                if (
                    ref["dtype"] != array.dtype.str
                    or ref["shape"] != list(array.shape)
                    or ref["sha256"] != digest(header + array.tobytes())
                ):
                    raise ValueError(f"golden identity mismatch for {name}")
                results[name] = array
        return document["golden_source"], results, [meta, npz]
    if historical is None:
        raise ValueError(
            "this calibration case requires --calibration-run with the original Spike console"
        )
    source = historical / build.relative_to(run)
    # The calibration run measured a possibly different kernel with exactly the
    # same argument bytes, order and public ABI. The console is a separate oracle.
    if (source / "harness.c").read_bytes() != (build / "harness.c").read_bytes():
        raise ValueError("calibration run used a different harness")
    result_file = source.parent / "capsule_result.json"
    tier = json.loads(result_file.read_bytes())["tiers"]["L2"]
    if (
        tier["status"] != "pass"
        or not tier["measured_now"]
        or tier["engine"] != "spike"
    ):
        raise ValueError(
            "calibration reference lacks a measured passing Spike execution"
        )
    console = source / "oracle_console.log"
    results = {}
    lines = iter(console.read_text().splitlines())
    for line in lines:
        if not line.startswith("OUT_B64_BEGIN "):
            continue
        _, version, name, rows, cols, width, sign = line.split()
        if (
            version != "v1"
            or name in results
            or sign not in ("s", "u")
            or width not in ("1", "2", "4", "8")
        ):
            raise ValueError("invalid output header")
        chunks = []
        for line in lines:
            if line == "OUT_B64_END":
                break
            label, index, count, encoded = line.split()
            chunk = base64.b64decode(encoded, validate=True)
            if (
                label != "OUT_B64_CHUNK"
                or int(index, 16) != len(chunks)
                or len(chunk) != int(count, 16)
            ):
                raise ValueError("invalid output packet")
            chunks.append(chunk)
        else:
            raise ValueError("truncated output stream")
        dtype = np.dtype("<" + ("i" if sign == "s" else "u") + width)
        results[name] = np.frombuffer(b"".join(chunks), dtype).reshape(
            int(rows), int(cols)
        )
    return (
        "archived_measured_spike_full_value_console",
        results,
        [result_file, console, source / "harness.c"],
    )


def compare(outputs, references, command):
    if set(outputs) != set(references):
        raise ValueError("historical logical outputs differ from reconstruction")
    records = {}
    for name, expected in references.items():
        field = command["tensors"][name]
        value = outputs[name]
        if isinstance(value, torch.Tensor):
            value = value.detach().contiguous().numpy()
        if (
            value.dtype != STORAGE[field["dtype"]]
            or list(value.shape) != field["shape"]
        ):
            raise AssertionError(f"logical ABI mismatch for {name}")
        np.testing.assert_array_equal(value, expected)
        records[name] = {
            "dtype": field["dtype"],
            "shape": field["shape"],
            "bytes_sha256": digest(value.tobytes()),
            "reference_bytes_sha256": digest(expected.tobytes()),
            "elements": value.size,
            "max_abs_error": 0,
        }
    return records


def replay(run, name, out, calibration_run=None, *, native=False):
    from m2m import convert

    fixture = run / "private_corpus_input/public" / name
    history = run / "joint_final_coverage/core/runs/gemmini-capsule-bench" / name
    build = history / "generated"
    capsule = yaml.safe_load((fixture / "capsule.yaml").read_bytes())
    command = json.loads((build / "command_buffer.json").read_bytes())
    inputs = original_inputs(build, capsule, command)
    model = FusedCapsule(capsule).eval()
    out.mkdir(parents=True, exist_ok=True)
    oracle, references, reference_paths = archived_outputs(
        fixture, build, calibration_run, run
    )
    with torch.no_grad():
        eager = compare(model(*inputs), references, command)
        converted = convert(model, inputs)
        converted.module.verify()
        if converted.opaque_calls:
            raise AssertionError(f"opaque conversion: {converted.opaque_calls}")
        exported = compare(
            converted.exported_program.module()(*inputs), references, command
        )
    (out / "forward.mlir").write_text(converted.mlir_text)
    (out / "forward.py").write_text(converted.exported_program.graph_module.code)
    paths = [fixture / n for n in ("capsule.yaml", "capsule.interface.mlir")]
    paths.extend(reference_paths)
    paths.extend(
        build / n for n in ("command_buffer.json", "readback_build.json", "harness.c")
    )
    result = {
        "case": name,
        "operation": model.op,
        "source_sha256": {
            os.path.relpath(p, run): digest(p.read_bytes()) for p in paths
        },
        "source_run": str(run.resolve()),
        "numeric_policy": capsule["numeric_policy"],
        "inputs_sha256": {
            k: digest(x.numpy().tobytes())
            for k, x in zip(model.operands, inputs, strict=True)
        },
        "oracle": oracle,
        "eager": eager,
        "exported": exported,
        "aten": sorted({s["overload"] for s in converted.original_aten_sites}),
        "verified_mlir": True,
        "opaque_calls": [],
        "mlir_sha256": digest(converted.mlir_text.encode()),
    }
    if native:
        from merlin.verification.native import compile_program, execute

        compiled = compile_program(converted.mlir_text, out / "native")
        values, _ = execute(
            compiled, [arg.value.numpy() for arg in converted.arguments], repeats=1
        )
        native_outputs = dict(zip(exported, values, strict=True))
        result["native_host"] = compare(native_outputs, references, command)
        result["host_tools"] = compiled["tools"]
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--case", action="append")
    cli.add_argument(
        "--calibration-run", type=Path, help="measured fresh10 calibration run"
    )
    cli.add_argument(
        "--native",
        action="store_true",
        help="compile and execute the converted MLIR on the host",
    )
    args = cli.parse_args()
    public = args.run / "private_corpus_input/public"
    names = args.case or sorted(
        p.name for p in public.iterdir() if p.name.startswith(("CH_", "P"))
    )
    results = []
    for name in names:
        record = replay(
            args.run, name, args.out / name, args.calibration_run, native=args.native
        )
        results.append(record)
        print(name, len(record["eager"]), "outputs matched", flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
