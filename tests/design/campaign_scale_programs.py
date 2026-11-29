"""Rebuild connected programs from their prepared ATen graphs and original tensors."""

import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_file

RECEIPTS = {
    "PG_source_attention_cache_representative": "ac0f76563961d85591afed5e2505f61a8e6511152a5b1b5f22893d1ffe9e71b2",
    "PG_source_repeated_inference_representative": "2cd7f19953223dde9c425bb789eb237ebfdb1cd4127a0417b69857efdc1e27ed",
    "PG_source_residual_block_medium": "0d26fb03728b34fe729b043189d43dd3df120061e3771e8487afe8d686fffec4",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def argument(value, env):
    if isinstance(value, list):
        return [argument(member, env) for member in value]
    if not isinstance(value, dict):
        return value
    if "node_id" in value:
        if value["value_id"] != value["node_id"] + ":v0":
            raise ValueError(f"Unexpected multi-result edge {value}")
        return env[value["node_id"]]
    if set(value) == {"float"}:
        return float(value["float"])
    if value.get("kind") == "device":
        return torch.device(value["value"])
    if value.get("kind") in {"memory_format", "dtype", "layout"}:
        return getattr(torch, value["value"].removeprefix("torch."))
    raise ValueError(f"Unknown graph literal {value}")


def program_case(directory):
    # Register PyTorch's decomposed affine quantization operators.
    import torch.ao.quantization.fx._decomposed

    receipt = json.loads(
        checked(
            directory / "source-capture-receipt.json", RECEIPTS[directory.name]
        ).read_bytes()
    )

    def artifact(name, local=None):
        return checked(
            directory / (local or ("source-capture-" + name)),
            receipt["artifacts"][name]["sha256"],
        )

    trace = json.loads(
        artifact("frontend-trace.json", "frontend-trace.json").read_bytes()
    )
    graph = torch.fx.Graph()
    env, inputs = {}, []
    weights = load_file(artifact("weights.safetensors", "capsule.weights.safetensors"))
    order = json.loads(artifact("input_order.json").read_bytes())
    with np.load(artifact("inputs.npz"), allow_pickle=False) as args:
        for node in trace["graphs"]["prepared"]["nodes"]:
            target = node["target"]
            if node["op"] == "placeholder":
                if node["input_kind"] == "USER_INPUT":
                    tensor = torch.from_numpy(args[f"in{order[target]}"])
                else:
                    tensor = weights[node["input_target"]]
                signature = node["results"][0]
                if (
                    tensor.dtype != getattr(torch, signature["dtype"])
                    or list(tensor.shape) != signature["shape"]
                ):
                    raise ValueError(f"Invalid captured argument {target}")
                inputs.append(tensor)
                value = graph.placeholder(target)
            elif node["op"] == "call_function":
                namespace, name, overload = target.split(".")
                if namespace not in {"aten", "quantized_decomposed"}:
                    raise ValueError(f"Unknown operator namespace {namespace}")
                function = getattr(
                    getattr(getattr(torch.ops, namespace), name), overload
                )
                value = graph.call_function(
                    function,
                    tuple(argument(node["args"], env)),
                    {k: argument(v, env) for k, v in node["kwargs"].items()},
                )
            elif node["op"] == "output":
                graph.output(tuple(argument(node["args"][0], env)))
                continue
            else:
                raise ValueError(f"Unknown graph node {node['op']}")
            env[node["id"]] = value
    graph.lint()
    reference = json.loads(artifact("integer-reference.json").read_bytes())
    outputs = []
    for value, sig in zip(reference["outputs"], reference["output_abi"], strict=True):
        array = np.asarray(value, dtype=np.float32)
        if sig["dtype"] != "f32" or list(array.shape) != sig["shape"]:
            raise ValueError("Unexpected output ABI")
        outputs.append(array)
    return torch.fx.GraphModule({}, graph), tuple(inputs), tuple(outputs)
