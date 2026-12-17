"""Compile direct and rolling windows from one PyTorch capture per geometry."""

from argparse import ArgumentParser
from pathlib import Path

import m2m
import torch
from torch import nn

from conversion.input_to_matrix.mixed import compile_mixed, supports_region
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared, write
from merlin.contracts import load_design
from merlin.oot.grading.phase import harness
from merlin.runtime.abi import signature
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools


class Convolution(nn.Module):
    def __init__(self, stride, padding, narrow):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.narrow = narrow

    def forward(self, image, weight, bias):
        x = image.permute(0, 3, 1, 2).int()
        w = weight.permute(3, 2, 0, 1).int()
        y = nn.functional.conv2d(x, w, bias, stride=self.stride, padding=self.padding)
        if self.narrow:
            return y.permute(0, 2, 3, 1).reshape(-1, bias.shape[0]).clamp(-128, 127).to(torch.int8)
        return y


def run_case(spec, out, *, geometry, plan, design, tools, timeout):
    batch, height, width, channels, filters, kernel, stride, padding, narrow = geometry
    rng = torch.Generator().manual_seed(20261213)
    args = (
        torch.randint(-8, 9, (batch, height, width, channels), dtype=torch.int8, generator=rng),
        torch.randint(-8, 9, (kernel, kernel, channels, filters), dtype=torch.int8, generator=rng),
        torch.randint(-32, 33, (filters,), dtype=torch.int32, generator=rng),
    )
    model = Convolution(stride, padding, narrow).eval()
    golden = model(*args).numpy()
    captured = m2m.convert(model, args)
    prepared = FrontendProgram.from_prepared_ir("forward", captured.mlir_text)
    lowered = lower_prepared(prepared, [design], plan, supports_region=supports_region)
    if lowered.program_schedule is None:
        raise ValueError("the experiment requires a checked standard program schedule")
    write([lowered], out, plan)
    (out / "received.mlir").write_text(captured.mlir_text)
    program = out / lowered.name
    sources = harness(program, signature(lowered.text), [value.numpy() for value in args], [golden],
                      exact_float=True, warmup=True)
    measurements = {}
    for choice in ("direct", "direct_overlap", "rolling", "rolling_grouped"):
        native = program / choice
        mixed = compile_mixed(program / "interface.mlir", spec, native, convolution=choice)
        dispatch, = mixed["dispatches"]
        if kernel == 1 and stride == 1 and padding == 0 and choice != "direct_overlap":
            view = dispatch["pointwise_dense_view"]
            assert view["window"]["input_shape"] == (batch, height, width, channels)
            assert view["dimensions"] == (batch * height * width, channels, filters)
            assert view["payload_copies"] == 0
        else:
            assert "pointwise_dense_view" not in dispatch
        if choice in ("rolling", "rolling_grouped") and kernel == 1:
            assert dispatch["path"] == "direct"
            assert dispatch["schedule_fallback"]["requested"] == choice
            assert "vertically reused source taps" in dispatch["schedule_fallback"]["reason"]
        else:
            assert dispatch["path"] == choice
        executable = native / "forward.elf"
        if error := tools.link([*sources, native / mixed["artifact"]], executable, host=True):
            raise RuntimeError(error)
        replay = replay_elf(executable, design.name, ("spike", "spike-timing"), native / "run",
                            design=spec.parent, tools=tools, timeout_s=timeout)
        assert replay["runs"][0]["passed"], replay
        receipt = native / mixed["program_schedule_lowering"]
        measurements[choice] = {"dispatch": dispatch, "replay": replay,
                                "program_schedule_lowering": receipt.relative_to(out).as_posix()}

    if kernel > 1:
        rolling = measurements["rolling"]["dispatch"]["rolling_window"]
        grouped = measurements["rolling_grouped"]["dispatch"]["rolling_window"]
        proof = rolling["proof"]
        assert proof["retained_rows_per_advance"] > 0
        assert proof["dynamic_stage_rows"] < proof["unstaged_reference_rows"]
        assert grouped["proof"]["dynamic_stage_rows"] == proof["dynamic_stage_rows"]
        assert grouped["physical"]["fences"]["transport"] < rolling["physical"]["fences"]["transport"]
        assert grouped["physical"]["fences"]["consumer"] == rolling["physical"]["fences"]["consumer"]
    return {
        "inputs_and_golden_sha256": sha256_file(program / "capture.bin"),
        "source_sha256": prepared.prepared_sha256,
        "measurements": measurements,
    }


def run(spec, destination, timeout):
    spec = spec.resolve()
    design = load_design(spec)
    tools = Tools.find()
    torch.set_num_threads(1)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    geometries = {
        # Strided mesh A walk, both spatial and channel/filter tails, and slot reset for a second image.
        "stride2-narrow": (2, 7, 33, 17, 19, 3, 2, 1, True),
        # Full raw result and more than one vertical frontier advance.
        "stride1-raw": (1, 6, 18, 5, 17, 3, 1, 1, False),
        "pointwise-fallback": (1, 6, 18, 5, 17, 1, 1, 0, True),
        "pointwise-batch-boundary": (2, 3, 5, 17, 9, 1, 1, 0, False),
        "pointwise-spatial-gather": (1, 7, 9, 5, 17, 1, 2, 1, True),
    }
    results = {
        name: run_case(spec, destination / name, geometry=geometry, plan=plan, design=design, tools=tools, timeout=timeout)
        for name, geometry in geometries.items()
    }
    write_pretty_json(destination / "comparison.json", results)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    run(args.design, args.out, args.timeout)
