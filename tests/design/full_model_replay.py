"""Generate PyTorch device-group programs from recorded Merlin group_program_v1 signatures.

The integer operands and answers come from the donor's content-addressed blob store.
Only shapes, operation parameters and quantization constants enter the exported module.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def read_record(path, sha256):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"record digest mismatch: {path}")
    return json.loads(raw)


def read_tensor(directory, key, spec):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid content address")
    array = np.load(directory / f"{key}.npy", allow_pickle=False)
    dtype = {"i8": np.int8, "i32": np.int32}[spec["dtype"]]
    if array.dtype != dtype or list(array.shape) != spec["shape"]:
        raise ValueError(f"{key}: array differs from recorded buffer ABI")
    # Reproduce the original BlobStore content address, independent of .npy encoding.
    digest = hashlib.sha256(f"{array.dtype.str}|{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).data)
    if digest.hexdigest() != key:
        raise ValueError(f"{key}: tensor hash mismatch")
    return torch.from_numpy(array)


class DeviceGroup(torch.nn.Module):
    def __init__(self, program):
        super().__init__()
        e = program["entry"]
        if (
            program["schema"] != "group_program_v1"
            or e["kind"] != "op"
            or e["operand_dtype"] != "int8"
        ):
            raise ValueError("requires a signed byte group_program_v1 operation")
        if program.get("transposed") or program.get("batch_shape"):
            raise ValueError("unsupported transposed or externally batched program")
        self.op = e["op"]
        if self.op not in ("matmul", "conv2d"):
            raise ValueError(f"unsupported program operation {self.op}")
        self.epilogue = tuple(e["epilogue"])
        if self.epilogue not in ((), ("bias_add",), ("bias_add", "acc_scale", "relu")):
            raise ValueError(f"unsupported epilogue {self.epilogue}")
        self.narrow = e.get("output_dtype", "i32") == "i8"
        if e.get("output_dtype", "i32") not in ("i32", "i8") or self.narrow != (
            "acc_scale" in self.epilogue
        ):
            raise ValueError("unsupported accumulator readout")
        if self.narrow:
            scales = torch.tensor(e["acc_scale_by_column"], dtype=torch.float32)
            if tuple(scales.shape) != (e["N"],):
                raise ValueError("requires one stored scale per output channel")
            self.register_buffer("scales", scales)
        if self.op == "conv2d":
            if program["column_order"] != ["tap_h", "tap_w", "channel"]:
                raise ValueError("unrecognized convolution weight layout")
            self.kernel = (e["kh"], e["kw"], e["ci"], e["N"])
            self.stride = tuple(e["stride"])
            self.dilation = tuple(e.get("dilation", [1, 1]))
            top, left, bottom, right = e["padding"]
            # All supported reference inputs have symmetric pad on both axes.
            if len(set((top, left, bottom, right))) != 1:
                raise ValueError("requires isotropic padding")
            self.pad = top

    def forward(self, x, w, bias=None):
        if self.op == "conv2d":
            weight = w.reshape(self.kernel).permute(3, 2, 0, 1).to(torch.int32)
            x = x.permute(0, 3, 1, 2).to(torch.int32)
            y = F.conv2d(
                x,
                weight,
                bias,
                stride=self.stride,
                padding=self.pad,
                dilation=self.dilation,
            )
            y = y.permute(0, 2, 3, 1).reshape(-1, weight.shape[0])
        else:
            y = torch.mm(x.to(torch.int32), w.to(torch.int32))
            if bias is not None:
                y = y + bias
        if self.narrow:
            y = (
                torch.relu(torch.round(y.to(torch.float32) * self.scales))
                .clamp(-128, 127)
                .to(torch.int8)
            )
        return y


def replay(calls, signatures, blobs, *, calls_sha256, signatures_sha256):
    recorded = read_record(calls, calls_sha256)
    description = read_record(signatures, signatures_sha256)
    if recorded["schema"] != "merlin.model_check.calls.v1":
        raise ValueError("requires recorded model_check calls")
    exported = {}
    results = []
    for call in recorded["calls"]:
        name = call["symbol"]
        buffers = description["call_buffers"][name]
        roles = [spec["role"] for spec in buffers]
        if (
            roles != call["roles"]
            or len(call["expected"]) != 1
            or len(call["operands"]) != len(buffers)
        ):
            raise ValueError(
                f"{name}: recorded operands or results differ from the group ABI"
            )
        definition = description["programs"][name]
        bias = "bias_add" in definition["entry"]["epilogue"]
        wanted = ["input_0", "weight_0", *(["bias_0"] if bias else []), "out_0"]
        if roles != wanted:
            raise ValueError(f"{name}: unsupported operand roles {roles}")
        # The final ABI operand is the destination buffer. It is not an input to the tensor equation.
        inputs = tuple(
            read_tensor(blobs, key, spec)
            for key, spec in zip(call["operands"][:-1], buffers[:-1], strict=True)
        )
        if name not in exported:
            exported[name] = torch.export.export(DeviceGroup(definition).eval(), inputs)
        got = exported[name].module()(*inputs)
        expected = read_tensor(blobs, call["expected"][0], buffers[-1])
        if (
            got.shape != expected.shape
            or got.dtype != expected.dtype
            or not torch.equal(got, expected)
        ):
            raise AssertionError(
                f"{name} call {call['ordinal']}: PyTorch output differs from frozen output"
            )
        results.append(
            {
                "symbol": name,
                "ordinal": call["ordinal"],
                "operation": definition["entry"]["op"],
                "elements": got.numel(),
                "expected": call["expected"][0],
            }
        )
    if set(exported) != set(description["programs"]):
        raise ValueError("capture omitted one or more recorded group programs")
    return {
        "schema": "gemmini.full_model_group_replay.v1",
        "engine": "torch.export on CPU",
        "torch": str(torch.__version__),
        "calls_sha256": calls_sha256,
        "signatures_sha256": signatures_sha256,
        "model": recorded["model"],
        "program": recorded["program"],
        "input": recorded["input"],
        "exported_programs": len(exported),
        "calls": results,
        "outputs_checked": sum(r["elements"] for r in results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("calls", "signatures", "blobs", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("calls-sha256", "signatures-sha256"):
        parser.add_argument("--" + arg, required=True)
    options = vars(parser.parse_args())
    destination = options.pop("out")
    with torch.inference_mode():
        report = replay(**options)
    with destination.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
