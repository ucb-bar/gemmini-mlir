"""Replay the October model capsules and full-model capture phases with PyTorch.

Run in the torch/torchao/numpy/PyYAML/safetensors environment:
  ATEN_CPU_CAPABILITY=default python tests/design/campaign_models.py CAMPAIGN OUT --diagnose-silu

Both archived PyTorch graphs bind the same inputs, integer weights and observer
parameters. Historical expected outputs are loaded after forward execution. Each
model row covers one captured invocation. Device placement, execution, quality
on datasets and stateful sessions need their respective separate tests.
"""

import argparse
import hashlib
import importlib.util
import json
import operator
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from torch.ao.quantization.fx import (
    _decomposed,  # noqa: F401  -- registers quantized_decomposed ops
)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(path, expected):
    actual = digest(path)
    require(actual == expected, f"hash mismatch: {path} {actual} != {expected}")
    return actual


def capture_tree(root):
    """Match the historical strict_tree_sha256 format (path NUL bytes NUL)."""
    tree = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"symlink in capture tree: {path}")
        if path.is_dir():
            continue
        tree.update(path.relative_to(root).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                tree.update(chunk)
        tree.update(b"\0")
    return tree.hexdigest()


def argument(value, fetch):
    if isinstance(value, list):
        return [argument(item, fetch) for item in value]
    if not isinstance(value, dict):
        return value
    if "node_id" in value:
        return fetch(value["node_id"])
    if "float" in value:
        return float(value["float"])
    if value.get("kind") == "device" and value["value"] == "cpu":
        return torch.device("cpu")
    if value.get("kind") in {"dtype", "layout", "memory_format"}:
        return getattr(torch, value["value"].removeprefix("torch."))
    raise ValueError(f"unsupported serialized PyTorch argument: {value}")


def operation(target):
    builtin = {
        "<built-in function getitem>": operator.getitem,
        "<built-in function ge>": operator.ge,
        "<built-in function le>": operator.le,
    }
    if target in builtin:
        return builtin[target]
    namespace, packet, overload = target.split(".")
    require(namespace in {"aten", "quantized_decomposed"}, f"unrecognized operator: {target}")
    return getattr(getattr(getattr(torch.ops, namespace), packet), overload)


def evaluate_nodes(nodes, bindings, subgraphs, census, resolve):
    """Evaluate one observed FX DAG, releasing intermediates at last use."""
    uses = Counter()
    for node in nodes:
        for value in [node["args"], *node["kwargs"].values()]:
            argument(value, lambda key: uses.update([key]))
    live = {}
    consumed = []
    arg_index = 0

    def lookup(key):
        consumed.append(key)
        return live[key]

    for node in nodes:
        consumed.clear()
        args = argument(node["args"], lookup)
        kwargs = {k: argument(v, lookup) for k, v in node["kwargs"].items()}
        if node["op"] == "placeholder":
            result = bindings[arg_index]
            arg_index += 1
            declared = node["results"][0]
            require(
                list(result.shape) == declared["shape"]
                and str(result.dtype) == "torch." + declared["dtype"],
                f"argument shape or dtype mismatch at {node['target']}",
            )
        elif node["op"] == "get_attr":
            result = subgraphs[node["target"]]
        elif node["op"] == "call_function":
            target = node["target"]
            if target == "wrap_with_set_grad_enabled":
                enabled, callee, *callee_args = args
                with torch.set_grad_enabled(enabled):
                    result = evaluate_nodes(callee, callee_args, subgraphs, census, resolve)
            else:
                result = resolve(target)(*args, **kwargs)
            census[target] += 1
        elif node["op"] == "output":
            require(arg_index == len(bindings), "incomplete graph argument binding")
            return list(args[0])
        else:
            raise ValueError(f"unsupported FX node: {node['op']}")
        live[node["id"]] = result
        for key in consumed:
            uses[key] -= 1
            if uses[key] == 0:
                del live[key]
    raise ValueError("missing output node")


def execute(trace, stage, weights, manifest, inputs, resolve=operation):
    graphs = {}
    for node in trace["graphs"][stage]["nodes"]:
        name = node["graph_id"].split(":", 2)[2]
        graphs.setdefault(name, []).append(node)
    bindings = []
    used_inputs = set()
    for node in graphs["root"]:
        if node["op"] != "placeholder":
            continue
        slot = manifest[str(len(bindings))]
        if slot["kind"] == "input":
            require(
                node["input_kind"] == "USER_INPUT" and slot["name"] == node["target"],
                f"input name mismatch at {node['target']}",
            )
            bindings.append(inputs[slot["name"]])
            used_inputs.add(slot["name"])
        else:
            require(slot["weight"] == node["input_target"], f"weight mismatch at {node['id']}")
            bindings.append(weights[slot["weight"]])
    require(len(bindings) == len(manifest) and used_inputs == set(inputs), "incomplete input binding")
    census = Counter()
    result = evaluate_nodes(graphs["root"], bindings, graphs, census, resolve)
    return result, dict(sorted(census.items()))


def summary(actual, expected, atol=0, rtol=0):
    value = actual.detach().cpu().numpy()
    require(value.shape == expected.shape, f"output shape mismatch: {value.shape} vs {expected.shape}")
    expected = expected.astype(value.dtype)
    delta = np.abs(value.astype(np.float64) - expected.astype(np.float64))
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "elements": value.size,
        "actual_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        "expected_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
        "exact_values": bool(np.array_equal(value, expected)),
        "max_abs": float(delta.max(initial=0)),
        "within_policy": bool(np.allclose(value, expected, atol=atol, rtol=rtol)),
    }


def unpack(value, archive):
    if not isinstance(value, dict):
        return np.asarray(value)
    require(value["$array"] == "golden.npz", "unexpected array archive")
    array = archive[value["key"]]
    require(
        str(array.dtype.str) == value["dtype"] and list(array.shape) == value["shape"],
        "archive shape or dtype mismatch",
    )
    header = f"{array.dtype.str}|{list(array.shape)}|".encode()
    require(
        hashlib.sha256(header + array.tobytes()).hexdigest() == value["sha256"],
        "archive array hash mismatch",
    )
    return array


def screen(directory, policy_directory):
    prefix = "capsule.weights.safetensors"
    files = [
        "capsule.pytorch.py",
        "frontend-trace.json",
        "frontend-evidence.json",
        prefix,
        prefix + ".manifest.json",
        "golden.yaml",
        "golden.npz",
    ]
    files += [x for x in ("source-capture-receipt.json", "profile.json") if (directory / x).exists()]
    bindings = {name: verify(directory / name, digest(policy_directory / name)) for name in files}
    bindings["capsule.yaml"] = digest(directory / "capsule.yaml")
    facts = read_json(directory / "frontend-evidence.json")
    verify(directory / facts["path"], facts["sha256"])
    for name, expected in facts["weights_sidecars"].items():
        verify(directory / name, expected)
    if "capture_receipt" in facts:
        receipt = facts["capture_receipt"]
        if isinstance(receipt, dict) and receipt.get("path"):
            verify(directory / receipt["path"], receipt["sha256"])
            verify(
                directory / "capsule.pytorch.py", read_json(directory / receipt["path"])["source"]["sha256"]
            )
    spec = importlib.util.spec_from_file_location("historical_model", directory / "capsule.pytorch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, positional = module.get_model_and_inputs()
    original = model.eval()(*positional)
    exported = torch.export.export(model, tuple(positional)).module()(*positional)
    manifest = read_json(directory / (prefix + ".manifest.json"))
    names = [slot["name"] for slot in manifest.values() if slot["kind"] == "input"]
    inputs = dict(zip(names, positional, strict=True))
    trace = read_json(directory / "frontend-trace.json")
    weights = load_file(directory / prefix)
    result, census = execute(trace, "quantized", weights, manifest, inputs)
    prepared, _ = execute(trace, "prepared", weights, manifest, inputs)
    golden = yaml.safe_load((directory / "golden.yaml").read_text())
    policy = yaml.safe_load((directory / "capsule.yaml").read_text())["numeric_policy"]
    with np.load(directory / "golden.npz", allow_pickle=False) as arrays:
        for i, tensor in enumerate(positional):
            binding = golden["oracle_provenance"]["inputs"][f"I{i}"]
            expected = unpack(binding["decoded"], arrays).reshape(binding["shape"])
            require(
                np.array_equal(tensor.numpy(), expected), f"loader input {i} differs from campaign input"
            )
        outputs = [
            summary(t, unpack(v, arrays), policy["atol"], policy["rtol"])
            for t, v in zip(result, golden["outputs"].values(), strict=True)
        ]
        prepared_outputs = [
            summary(t, unpack(v, arrays), policy["atol"], policy["rtol"])
            for t, v in zip(prepared, golden["outputs"].values(), strict=True)
        ]
        orig = torch.utils._pytree.tree_leaves(original)
        exp = torch.utils._pytree.tree_leaves(exported)
        raw_export_exact = all(torch.equal(a, b) for a, b in zip(orig, exp, strict=True))
        require(raw_export_exact, "exported source differs from original loader eager execution")
        raw_reference = (
            [
                summary(t, unpack(v, arrays))
                for t, v in zip(orig, golden["float_reference"]["outputs"].values(), strict=True)
            ]
            if "float_reference" in golden
            else []
        )
    return {
        "scope": "archived quantized source screen, one invocation",
        "bindings": bindings,
        "inputs_exact": len(positional),
        "original_loader_eager_vs_export_exact": raw_export_exact,
        "float_reference_outputs": raw_reference,
        "operators": census,
        "outputs": outputs,
        "archived_graph": str(directory / "frontend-trace.json"),
        "prepared_outputs": prepared_outputs,
        "numeric_policy": policy,
        "pytorch_status": "pass" if all(o["within_policy"] for o in outputs) else "fail",
    }


def decompose_silu(target):
    if target == "aten.silu.default":
        return lambda x: x * torch.sigmoid(x)
    return operation(target)


def phase(directory, model, phase_name, diagnose_silu):
    attested = read_json(Path(model["capture_execution_attestation"]))["capture"]
    if "programs" in attested:
        attested = next(p for p in attested["programs"] if p["name"] == phase_name)
    receipt_hash = verify(directory / "capture_receipt.json", attested["receipt_sha256"])
    receipt = read_json(directory / "capture_receipt.json")
    names = [
        "inputs.npz",
        "input_order.json",
        "frontend-trace.json",
        "weights.safetensors",
        "weights.safetensors.manifest.json",
        "meta.json",
        "golden.npy",
    ]
    bindings = {name: verify(directory / name, receipt["artifacts"][name]["sha256"]) for name in names}
    order = read_json(directory / "input_order.json")
    with np.load(directory / "inputs.npz", allow_pickle=False) as archived:
        require(len(order) == len(archived), "input order and file count differ")
        inputs = {k: torch.from_numpy(archived[f"in{i}"]) for k, i in order.items()}
    trace = read_json(directory / "frontend-trace.json")
    weights = load_file(directory / "weights.safetensors")
    manifest = read_json(directory / "weights.safetensors.manifest.json")
    result, census = execute(trace, "quantized", weights, manifest, inputs)
    prepared, _ = execute(trace, "prepared", weights, manifest, inputs)
    meta = read_json(directory / "meta.json")
    abi = meta["output_abi"]
    expected = read_json(directory / "golden.json")
    expected = [expected] if len(abi) == 1 else expected
    types = {"f32": np.float32, "i64": np.int64, "i1": np.bool_, "bool": np.bool_}
    outputs = []
    prepared_outputs = []
    for tensor, lowered, value, declared in zip(result, prepared, expected, abi, strict=True):
        reference = np.asarray(value, dtype=types[declared["dtype"]])
        require(
            list(tensor.shape) == declared["shape"] and tensor.numpy().dtype == reference.dtype,
            "result disagrees with original output ABI",
        )
        outputs.append(summary(tensor, reference))
        prepared_outputs.append(summary(lowered, reference))
    independent = directory / "integer-reference.json"
    independent_outputs = []
    if independent.is_file():
        bindings[independent.name] = verify(independent, receipt["artifacts"][independent.name]["sha256"])
        document = read_json(independent)
        require(document["output_abi"] == abi, "independent PT2E integer oracle ABI mismatch")
        independent_outputs = [
            summary(t, np.asarray(v)) for t, v in zip(result, document["outputs"], strict=True)
        ]
        require(
            all(o["exact_values"] for o in independent_outputs),
            "quantized ATen result differs from independent captured PT2E integer reference",
        )
    probe = None
    if diagnose_silu and census.get("aten.silu.default"):
        experiment, _ = execute(trace, "quantized", weights, manifest, inputs, resolve=decompose_silu)
        changes = [summary(t, np.asarray(v)) for t, v in zip(experiment, expected, strict=True)]
        probe = {
            "changed_op": "aten.silu.default",
            "replacement": "x * aten.sigmoid.default(x)",
            "executed_replacements": census["aten.silu.default"],
            "outputs": changes,
            "matches_every_prepared_output_byte": all(
                a["actual_sha256"] == b["actual_sha256"]
                for a, b in zip(changes, prepared_outputs, strict=True)
            ),
        }
    saved_zero = np.load(directory / "golden.npy", allow_pickle=False)
    require(
        np.array_equal(saved_zero, np.asarray(expected[0], dtype=saved_zero.dtype)),
        "result zero differs between historical JSON and NPY",
    )
    return {
        "scope": "one original captured phase invocation with frozen post-quantization ATen and weights",
        "prepared_outputs": prepared_outputs,
        "archived_graph": str(directory / "frontend-trace.json"),
        "independent_pt2e_outputs": independent_outputs,
        "silu_diagnostic": probe,
        "capture": str(directory),
        "receipt_sha256": receipt_hash,
        "bindings": bindings,
        "golden_json_sha256": digest(directory / "golden.json"),
        "recipe_sha256": meta.get("recipe_sha256"),
        "inputs_exact": len(inputs),
        "operators": census,
        "outputs": outputs,
        "numeric_policy": {"atol": 0, "rtol": 0},
        "pytorch_status": "pass" if all(o["within_policy"] for o in outputs) else "fail",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--diagnose-silu",
        action="store_true",
        help="measure the isolated effect of decomposing every SiLU in each affected phase",
    )
    parser.add_argument(
        "--require-prepared",
        action="store_true",
        help="also fail the command if decomposed/prepared PyTorch differs from the frozen golden",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(
        torch.backends.cpu.get_cpu_capability() == "DEFAULT",
        "capture replay needs ATEN_CPU_CAPABILITY=default",
    )
    runtime = {
        "python": sys.executable,
        "aten_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    coverage = read_json(args.campaign / "joint_final_coverage/coverage.json")["groups"]
    corpus = args.campaign / "private_corpus_input"
    models = yaml.safe_load((args.campaign / "private_full_model_input/spec.yaml").read_text())["models"]
    rows = []

    def write(group, case, data):
        row = {
            "group": group,
            "historical_obligation": case,
            "historical_final_campaign_status": coverage[group]["obligations"][case]["status"],
            "historical_record": coverage[group]["obligations"][case],
            "runtime": runtime,
            "prepared_status": "pass"
            if all(o["within_policy"] for o in data["prepared_outputs"])
            else "fail",
            "device_replayed": False,
            "torch_version": torch.__version__,
            **data,
        }
        target = args.out / case / "result.json"
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        (args.out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(case, "quantized", row["pytorch_status"], "prepared", row["prepared_status"], flush=True)

    with torch.inference_mode():
        for path in sorted((corpus / "policy/3").iterdir()):
            if path.name in coverage["core"]["obligations"]:
                write("core", path.name, screen(corpus / "public" / path.name, path))
        for model in models:
            root = Path(model["capture"])
            for key in ("capture_selection", "capture_execution_attestation"):
                verify(Path(model[key]), model[key + "_sha256"])
            actual_tree = capture_tree(root)
            require(
                actual_tree == model["capture_tree_sha256"],
                f"capture tree differs for {root}: {actual_tree}",
            )
            for name in coverage["models"]["obligations"]:
                family, stage = name.split("/")
                if family == model["id"]:
                    directory = root / "stages" / stage if (root / "stages").is_dir() else root
                    row = phase(directory, model, stage, args.diagnose_silu)
                    write(
                        "models",
                        name,
                        {
                            **row,
                            "capture_tree_sha256": actual_tree,
                            "selection_sha256": model["capture_selection_sha256"],
                        },
                    )
    return int(
        any(
            r["pytorch_status"] != "pass" or (args.require_prepared and r["prepared_status"] != "pass")
            for r in rows
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
