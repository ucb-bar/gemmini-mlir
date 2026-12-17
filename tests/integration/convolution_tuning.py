"""Tune ordinary placed Gemmini convolution on independently authored input shapes."""

from argparse import ArgumentParser
from pathlib import Path

import m2m
import numpy as np
import pytest
import torch
from xdsl.dialects import bufferization, builtin, memref
from xdsl.dialects.linalg.ops import TransposeOp

from conversion.input_to_matrix import convolution_tuning
from conversion.input_to_matrix.convolution_tuning import (
    BASELINE, DRAINED_BASELINE, MASKED_WRITE_REFUSAL, _physical_dispatches, tune_mixed_convolution,
)
from conversion.input_to_matrix.mixed import supports_region
from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared, write
from merlin.compiler.placement.experiment import TrialUnavailable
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


def reject_bad_baselines(source, spec, target, inputs, golden):
    """A forged observation, timeout, or invalid output cannot admit a second baseline."""
    replay = convolution_tuning.replay_elf

    def corrupt(engine, mutation):
        def report(elf, target_name, engines, out, **kwargs):
            result = replay(elf, target_name, engines, out, **kwargs)
            timing = result["runs"][1]
            path = out / "spike-timing/spike-timing.json"
            if engine == "report":
                write_pretty_json(path, measurement.read(path) | mutation)
            else:
                timing["profile"].update(mutation)
                write_pretty_json(out / "elf-replay.json", result)
            return result
        return report

    def reject_commands(*args):
        raise ValueError("rejected command proof")

    receipts = {}
    for name, replay_one, match in (
        ("unbound-report", corrupt("report", {"elf_sha256": "0" * 64}), "counter evidence"),
        ("malformed-profile", corrupt("profile", {"unresolved": MASKED_WRITE_REFUSAL}), "complete timing sample"),
        ("opaque-timeout", corrupt("profile", {"timeout_s": 90}), "complete timing sample"),
        ("bad-golden", replay, "exact results"),
        ("bad-commands", replay, "rejected command proof"),
    ):
        bad_target = target / name
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(convolution_tuning, "replay_elf", replay_one)
            if name == "bad-commands":
                patch.setattr(convolution_tuning.dispatch_commands, "verify", reject_commands)
            expected_output = golden + 1 if name == "bad-golden" else golden
            with pytest.raises(TrialUnavailable, match=match) as error:
                tune_mixed_convolution(source, spec, bad_target, inputs, [expected_output], budget=0)
        assert not (bad_target / DRAINED_BASELINE).exists()
        assert not (bad_target / "convolution-tuning.json").exists()
        report = bad_target / BASELINE / "trial-1/elf-replay.json"
        receipts[name] = {"detail": str(error.value), "replay": report.relative_to(target).as_posix(),
                          "replay_sha256": sha256_file(report), "drained_baseline_compiled": False}
    write_pretty_json(target / "negative-checks.json", receipts)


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
        ("masked-tail", True, (1, 19, 9, 21), (23, 19, 3, 3), 2, "confirmed_on_runner"),
    ):
        fixture_generator = generator
        low, high = -5, 6
        if name == "masked-tail":
            # Previously checked raw-INT32 tail with a refused masked store/cache epoch.
            fixture_generator = torch.Generator().manual_seed(20261217)
            low, high = -128, 128
        args = tuple(torch.randint(low, high, shape, generator=fixture_generator, dtype=torch.int8)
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
        if name not in ("held-out-tail", "nchw-oihw", "masked-tail"):
            assert result["selected"] == BASELINE
        if name == "held-out-pointwise":
            assert set(result["unavailable"]) == {"rolling", "rolling_grouped"}
        if name == "held-out-tail":
            assert len(result["trials"]["comparisons"]) == 2
        if name == "nchw-oihw":
            assert result["selected"] == DRAINED_BASELINE
            physical, = result["baseline"]["physical_dispatches"]
            assert [row["shape"] for row in physical["inputs"]] == [[1, 9, 9, 7], [3, 3, 7, 21]]
            assert [row["shape"] for row in physical["outputs"]] == [[81, 21]]
            reject_relabelled_transpose(source.read_text(), target / "tuning" / result["baseline"]["choice"])
        if name == "masked-tail":
            incumbent, refused = result["baseline"], result["baseline_refusal"]
            assert incumbent["choice"] == DRAINED_BASELINE
            assert refused["choice"] == BASELINE and refused["domain_refusal"] == MASKED_WRITE_REFUSAL
            assert refused["cycles"] is None and incumbent["cycles"] > 0
            assert refused["physical_dispatches"] == incumbent["physical_dispatches"]
            overlap_proof = measurement.read(target / "tuning" / BASELINE / "program-schedule-lowering.json")
            drained_proof = measurement.read(target / "tuning" / DRAINED_BASELINE / "program-schedule-lowering.json")
            assert overlap_proof.pop("device_object_sha256") != drained_proof.pop("device_object_sha256")
            assert overlap_proof == drained_proof
            assert refused["matching_host_graph_sha256"] == drained_proof["host_graph_sha256"]
            assert refused["matching_program_schedule_sha256"] == drained_proof["program_schedule_sha256"]
            clipped, = refused["commands"].values()
            assert clipped["computes"] > 0 and clipped["fences"] > 0
            assert len(result["trials"]["comparisons"]) == 2
            assert all(comparison["baseline"] == DRAINED_BASELINE for comparison in result["trials"]["comparisons"])
            reject_bad_baselines(source, spec, target, [value.numpy() for value in args], golden)
        outcomes[name] = {"selected": result["selected"], "status": result["status"],
                          "unavailable": result["unavailable"], "source_sha256": result["source_sha256"]}
    write_pretty_json(out / "outcomes.json", outcomes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.design, args.out)
