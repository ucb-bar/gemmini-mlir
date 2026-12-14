"""Recover a window and its legal output fusion from real frontend IR."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
m2m = pytest.importorskip("m2m")
pytest.importorskip("merlin.compiler.pipeline")

from conversion.input_to_matrix import window
from merlin.common.paths import repo_root
from merlin.compiler import interface
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading.families import conv_program

FUSION = {"schema": "merlin.plan", "placement": {"automatic": {
    "fusion": {"prefer": ["direct_convolution", "retain"]},
}}}


class QuantizedConv(torch.nn.Module):
    def __init__(self, padding, stride, return_accumulator):
        super().__init__()
        self.padding = padding
        self.stride = stride
        self.return_accumulator = return_accumulator

    def forward(self, image, weights, bias):
        result = torch.nn.functional.conv2d(image.permute(0, 3, 1, 2).int(),
                                            weights.permute(3, 2, 0, 1).int(), bias,
                                            stride=self.stride, padding=self.padding)
        narrowed = result.permute(0, 2, 3, 1).reshape(-1, bias.shape[0]).clamp(-128, 127).to(torch.int8)
        return (narrowed, result) if self.return_accumulator else narrowed


@pytest.mark.parametrize(
    "batch,kernel,padding,stride,return_accumulator",
    [(1, 1, 0, 1, False), (2, 3, 1, 2, False), (2, 3, 0, 1, True)],
)
def test_match_preserves_window_geometry_and_observable_results(batch, kernel, padding, stride, return_accumulator):
    spec = repo_root() / "examples/designs/gemmini/spec"
    if not spec.is_dir():
        pytest.skip("requires a local Merlin design checkout")
    model = QuantizedConv(padding, stride, return_accumulator).eval()
    image = torch.zeros((batch, 19, 23, 18), dtype=torch.int8)
    weights = torch.zeros((kernel, kernel, 18, 35), dtype=torch.int8)
    bias = torch.zeros((35,), dtype=torch.int32)
    captured = m2m.convert(model, (image, weights, bias))
    program = FrontendProgram.from_prepared_ir("forward", captured.mlir_text)
    lowered = lower_prepared(program, [load_design(spec)], FUSION)
    module = ir.parse(lowered.text)

    dispatch, = (op for op in module.walk() if interface.op_name(op) == interface.DISPATCH)
    assert dispatch.attributes["schedule"].data == "direct_convolution"
    conv = window.match(dispatch)
    assert conv is not None
    assert conv.window.input_shape == image.shape
    assert conv.window.kernel == (kernel, kernel)
    assert conv.window.padding == (padding,) * 4
    assert conv.window.stride == (stride, stride)
    assert conv.filters == bias.shape[0]
    assert (window.epilogue(conv, dispatch) is None) == return_accumulator


def test_packed_windows_require_tap_order_to_match_weight_layout():
    spec = repo_root() / "examples/designs/gemmini/spec"
    if not spec.is_dir():
        pytest.skip("requires a local Merlin design checkout")
    prepared = conv_program({"c": 18, "f": 35, "kernel": 3, "stride": 2, "h": 19, "w": 23})
    program = FrontendProgram.from_prepared_ir("forward", prepared)
    design = load_design(spec)
    module = ir.parse(lower_prepared(program, [design], FUSION).text)

    dispatch, = (op for op in module.walk() if interface.op_name(op) == interface.DISPATCH)
    conv = window.match(dispatch)
    assert conv is not None
    assert conv.window.input_shape == (1, 19, 23, 18)
    assert conv.window.stride == (2, 2)
    assert conv.window.padding == (1, 1, 1, 1)
    assert not conv.transpose_output

    concat = dispatch.operands[0].owner
    first, second, *taps = concat.operands
    concat.operands = [second, first, *taps]
    assert window.match(dispatch) is None
    with pytest.raises(interface.InterfaceError, match="verified raw convolution window"):
        interface.verify(module, [design])


@pytest.mark.parametrize("same_weight,same_scale,expected", [(True, True, 1), (False, True, 2), (True, False, 2)])
def test_scaled_projection_fusion_uses_ssa_identity_and_readout(same_weight, same_scale, expected):
    class Projections(torch.nn.Module):
        def forward(self, a, b, w, v):
            def project(x, weight, gain):
                return (torch._int_mm(x, weight).float() * gain).round().clamp(-128, 127).to(torch.int8)

            return project(a, w, 0.5), project(b, w if same_weight else v, 0.5 if same_scale else 0.25)

    design = load_design(repo_root() / "examples/designs/gemmini/spec")
    args = tuple(torch.ones((16, 16), dtype=torch.int8) for _ in range(4))
    program = FrontendProgram.from_prepared_ir("forward", m2m.convert(Projections(), args).mlir_text)
    compiled = lower_prepared(program, [design], FUSION)
    module = ir.parse(compiled.text)
    assert interface.verify(module, [design])["dispatches"] == {"gemmini": expected}
    assert ("retain" in compiled.text) == (expected == 1)
