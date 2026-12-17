"""Tune ordinary placed Gemmini convolution on independently authored input shapes."""

from argparse import ArgumentParser
from pathlib import Path

import m2m
import numpy as np
import pytest
import torch
from xdsl.dialects import bufferization, builtin, memref
from xdsl.dialects.linalg.ops import TransposeOp

from conversion.input_to_matrix.convolution_tuning import BASELINE, _physical_dispatches, tune_mixed_convolution
from conversion.input_to_matrix.mixed import supports_region
from merlin.common.digest import sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared, write
from merlin.contracts import load_design
from merlin.oot.grading import measurement
from merlin.oot.repository.dispatch_checks import requirements
from merlin.runtime.toolchain import Tools


class Convolution(torch.nn.Module):
    def __init__(self, channels_first):
        super().__init__()
        self.channels_first = channels_first

    def forward(self, image, kernel):
        if not self.channels_first:
            image = image.permute(0, 3, 1, 2)
            kernel = kernel.permute(3, 2, 0, 1)
        return torch.nn.functional.conv2d(image.int(), kernel.int(), padding=1)


def reject_relabelled_transpose(source, directory):
    """An equal-shape transpose mutation fails even when the proof hash is updated."""
    proof_file = directory / "program-schedule-lowering.json"
    host_file = directory / "host.graph.mlir"
    original = host_file.read_text()
    proof = measurement.read(proof_file)
    module = ir.parse(original, dialects=(bufferization.Bufferization, memref.MemRef))
    image = next(op for op in module.walk() if isinstance(op, TransposeOp)
                 and tuple(op.permutation.get_values()) == (0, 2, 3, 1))
    image.properties["permutation"] = builtin.DenseArrayBase.from_list(builtin.i64, [0, 3, 2, 1])
    module.verify()  # The square image has the same memref shape after either permutation.
    edited = ir.print_generic(module)
    host_file.write_text(edited)
    try:
        write_pretty_json(proof_file, proof | {"host_graph_sha256": sha256_text(edited)})
        with pytest.raises(ValueError, match="scheduled placement, SSA ports, or effects"):
            _physical_dispatches(source, directory, measurement.read(directory / "mixed.json"), requirements(source),
                                 Tools.find(), 30)
    finally:
        host_file.write_text(original)
        write_pretty_json(proof_file, proof)


def run(spec, out):
    out.mkdir(parents=True, exist_ok=False)
    design = load_design(spec)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(6656)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    outcomes = {}
    for name, channels_first, input_shape, weight_shape, budget, status in (
        ("held-out-tail", False, (1, 11, 27, 7), (3, 3, 7, 21), 2, "confirmed_on_runner"),
        ("held-out-pointwise", False, (1, 8, 21, 7), (1, 1, 7, 21), 2, "no_eligible_rolling"),
        ("unmeasured", False, (1, 13, 19, 9), (3, 3, 9, 17), 0, "budget_zero"),
        ("nchw-oihw", True, (1, 7, 9, 9), (21, 7, 3, 3), 0, "budget_zero"),
    ):
        args = tuple(torch.randint(-5, 6, shape, generator=generator, dtype=torch.int8)
                     for shape in (input_shape, weight_shape))
        model = Convolution(channels_first)
        golden = model(*args).numpy()
        prepared = FrontendProgram.from_prepared_ir("forward", m2m.convert(model, args).mlir_text)
        lowered = lower_prepared(prepared, [design], plan, supports_region=supports_region)
        target = out / name
        write([lowered], target, plan)
        np.savez(target / "inputs.npz", *(value.numpy() for value in args))
        np.savez(target / "goldens.npz", golden)
        source = target / "forward" / "interface.mlir"
        result = tune_mixed_convolution(source, spec, target / "tuning",
                                        [value.numpy() for value in args], [golden], budget=budget)
        assert result["status"] == status
        if name != "held-out-tail":
            assert result["selected"] == BASELINE
        if name == "held-out-pointwise":
            assert set(result["unavailable"]) == {"rolling", "rolling_grouped"}
        if name == "held-out-tail":
            assert len(result["trials"]["comparisons"]) == 2
        if channels_first:
            physical, = result["baseline"]["physical_dispatches"]
            assert [row["shape"] for row in physical["inputs"]] == [[1, 9, 9, 7], [3, 3, 7, 21]]
            assert [row["shape"] for row in physical["outputs"]] == [[81, 21]]
            reject_relabelled_transpose(source.read_text(), target / "tuning" / BASELINE)
        outcomes[name] = {"selected": result["selected"], "status": result["status"],
                          "unavailable": result["unavailable"], "source_sha256": result["source_sha256"]}
    write_pretty_json(out / "outcomes.json", outcomes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.design, args.out)
