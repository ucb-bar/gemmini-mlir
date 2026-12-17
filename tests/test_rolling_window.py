"""Check refusal and emitted rolling-window receipts without a simulator."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from conversion.input_to_matrix import direct_conv, rolling_conv
from merlin.common.digest import sha256_text
from merlin.common.paths import repo_root
from merlin.compiler.discovery.convolution_window import fits_index_width
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts import load_design


@pytest.fixture
def design():
    return load_design(repo_root() / "examples/designs/gemmini/spec")


def convolution(shape, kernel=(3, 3), stride=(2, 2), pad=(1, 1, 1, 1)):
    window = Window2D(shape, kernel, stride, padding=pad)
    return SimpleNamespace(window=window, filters=19, fits_index_width=lambda bits: fits_index_width(window, 19, bits))


def test_pointwise_staging_keeps_non_dense_indexing_and_native_index_limits(design):
    for stride, pad in (
        ((2, 2), (0, 0, 0, 0)),
        ((1, 1), (1, 0, 0, 0)),
    ):
        conv = convolution((2, 3, 5, 17), kernel=(1, 1), stride=stride, pad=pad)
        source, view = direct_conv.emit(conv, design, "matmul", "dispatch")
        assert view is None
        assert "B = 2, H = 3, W = 5" in source

    # All actual byte offsets fit in signed int. Only the extra full-tile
    # increment would overflow if the physical row loop collapsed this window.
    window = Window2D((1, 2, 2**30 - 1, 1), (1, 1))
    conv = SimpleNamespace(window=window, filters=1, fits_index_width=lambda bits: fits_index_width(window, 1, bits))
    assert conv.fits_index_width(32)
    source, view = direct_conv.emit(conv, design, "matmul", "dispatch")
    assert view is None
    assert "H = 2, W = 1073741823" in source


def test_counts_checked_frontier_and_disjoint_buffers(design):
    conv = convolution((2, 7, 33, 17))
    source, mlir, receipt = rolling_conv.emit(conv, design, "matmul", "dispatch", "a" * 64, fused=True)
    assert receipt["proof"]["actual_ir_sha256"] == sha256_text(mlir)
    assert receipt["proof"]["dynamic_stage_rows"] == 18
    assert receipt["proof"]["unstaged_reference_rows"] == 24
    assert receipt["physical"]["channel_planes"] == 2
    assert receipt["physical"]["input_row_stride"] == 2
    ring, weights = receipt["physical"]["ring_scratchpad_rows"], receipt["physical"]["weight_scratchpad_rows"]
    assert ring[1] <= receipt["physical"]["scratchpad_bank_rows"]
    assert ring[1] == weights[0] < weights[1] <= design.memory("scratchpad")["rows"]
    assert "gemmini_extended_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0, 2, 0, 0)" in source
    assert "rolling_window.await" in mlir and "rolling_window.complete" in mlir


def test_group_cuts_transport_fences_and_preserves_consumer_fences(design):
    conv = convolution((2, 7, 33, 17))
    source, mlir, receipt = rolling_conv.emit(
        conv, design, "matmul", "dispatch", "a" * 64, fused=True, group_rows=True,
    )
    assert receipt["proof"]["actual_ir_sha256"] == sha256_text(mlir)
    assert receipt["proof"]["output_rows_per_group"] == 4
    assert receipt["proof"]["dynamic_stage_rows"] == 18
    assert receipt["physical"]["fences"] == {"transport": 2, "consumer": 16}
    assert receipt["physical"]["ring_scratchpad_rows"][1] == receipt["physical"]["weight_scratchpad_rows"][0]
    assert "rolling_window.consume_group" in mlir
    assert " + 1 < 4) gemmini_fence();" in source


def test_group_refuses_when_larger_ring_or_issue_binding_is_unavailable(design):
    from copy import deepcopy

    conv = convolution((2, 7, 257, 17))
    rolling_conv.emit(conv, design, "matmul", "dispatch", "a" * 64)
    with pytest.raises(rolling_conv.RollingUnavailable, match="two or more output rows"):
        rolling_conv.emit(conv, design, "matmul", "dispatch", "a" * 64, group_rows=True)

    software = deepcopy(design.software)
    software["programming"]["retirement"] = "unspecified"
    with pytest.raises(rolling_conv.RollingUnavailable, match="independent load retirement"):
        rolling_conv.emit(convolution((2, 7, 33, 17)), replace(design, software=software),
                          "matmul", "dispatch", "a" * 64, group_rows=True)


@pytest.mark.parametrize(("shape", "kernel", "stride", "message"), [
    ((1, 7, 33, 17), (1, 1), (1, 1), "vertically reused source taps"),
    ((1, 7, 2500, 80), (3, 3), (1, 1), "does not fit one scratchpad bank"),
])
def test_refuses_non_reusing_or_oversized_window(design, shape, kernel, stride, message):
    with pytest.raises(rolling_conv.RollingUnavailable, match=message):
        rolling_conv.emit(convolution(shape, kernel, stride), design, "matmul", "dispatch", "a" * 64)


def test_refuses_incompatible_strided_mesh_encoding(design):
    from copy import deepcopy

    isa = deepcopy(design.isa)
    for ins in isa["instructions"]:
        if ins["id"] == "CONFIG":
            for form in ins["payloads"]:
                if form["name"] == "execute":
                    for register in form["registers"]:
                        for field in register["fields"]:
                            if field["name"] == "a_stride":
                                field["offset"] += 1
                                field["width"] -= 1
    with pytest.raises(rolling_conv.RollingUnavailable) as refused:
        rolling_conv.emit(convolution((2, 7, 33, 17)), replace(design, isa=isa), "matmul", "dispatch", "a" * 64)
    assert "CONFIG.execute.rs1.a_stride" in str(refused.value)
