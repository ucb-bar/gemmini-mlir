"""Tune ordinary placed Gemmini convolution on independently authored input shapes."""

from argparse import ArgumentParser
from pathlib import Path

import m2m
import numpy as np
import torch

from conversion.input_to_matrix.convolution_tuning import BASELINE, tune_mixed_convolution
from conversion.input_to_matrix.mixed import supports_region
from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared, write
from merlin.contracts import load_design


class Convolution(torch.nn.Module):
    def forward(self, image, kernel):
        lhs = image.permute(0, 3, 1, 2).int()
        rhs = kernel.permute(3, 2, 0, 1).int()
        return torch.nn.functional.conv2d(lhs, rhs, padding=1)


def run(spec, out):
    out.mkdir(parents=True, exist_ok=False)
    design = load_design(spec)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(6656)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    outcomes = {}
    for name, input_shape, weight_shape, budget, status in (
        ("held-out-tail", (1, 11, 27, 7), (3, 3, 7, 21), 2, "confirmed_on_runner"),
        ("held-out-pointwise", (1, 8, 21, 7), (1, 1, 7, 21), 2, "no_eligible_rolling"),
        ("unmeasured", (1, 13, 19, 9), (3, 3, 9, 17), 0, "budget_zero"),
    ):
        args = tuple(torch.randint(-5, 6, shape, generator=generator, dtype=torch.int8)
                     for shape in (input_shape, weight_shape))
        golden = Convolution()(*args).numpy()
        prepared = FrontendProgram.from_prepared_ir("forward", m2m.convert(Convolution(), args).mlir_text)
        lowered = lower_prepared(prepared, [design], plan, supports_region=supports_region)
        target = out / name
        write([lowered], target, plan)
        np.savez(target / "inputs.npz", *(value.numpy() for value in args))
        np.savez(target / "goldens.npz", golden)
        result = tune_mixed_convolution(target / "forward" / "interface.mlir", spec, target / "tuning",
                                        [value.numpy() for value in args], [golden], budget=budget)
        assert result["status"] == status
        if name != "held-out-tail":
            assert result["selected"] == BASELINE
        if name == "held-out-pointwise":
            assert set(result["unavailable"]) == {"rolling", "rolling_grouped"}
        if name == "held-out-tail":
            assert len(result["trials"]["comparisons"]) == 2
        outcomes[name] = {"selected": result["selected"], "status": result["status"],
                          "unavailable": result["unavailable"], "source_sha256": result["source_sha256"]}
    write_pretty_json(out / "outcomes.json", outcomes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.design, args.out)
