"""The generated native repository implements its declared raw-tile schedule."""

import json
from pathlib import Path

import pytest

merlin = pytest.importorskip("merlin.oot.repository.scaffold")

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from compiler.generate_oot import generate
from merlin.common.digest import sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op, tile_program
from merlin.compiler.placement.outlined import adapt_tile_panel
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile, matmul_program


def test_native_gemmini_acknowledges_a_verified_residency_edge(tmp_path, monkeypatch):
    spec = Path(merlin.__file__).parents[4] / "examples/designs/gemmini/spec"
    if not spec.is_dir():
        pytest.skip("requires a local Merlin design checkout")
    design = load_design(spec)
    repo = generate(spec, tmp_path / "repository")
    signature = ir.entry_function(ir.parse(tile_program(design, "matmul"))).function_type
    lhs, rhs = signature.inputs.data
    args = [lhs, lhs, rhs]
    block = Block(arg_types=args)
    first, second, weight = block.args
    tiles = [tile_op(design, "matmul", (activation, weight)) for activation in (first, second)]
    results = [op.results[0] for op in tiles]
    block.add_ops([*tiles, func.ReturnOp(*results)])
    entry = func.FuncOp("forward", (args, [value.type for value in results]), Region(block))
    module = builtin.ModuleOp([entry])
    stamp(module, "forward", {design.name: design.sha256})
    edge, = reuse_options(entry, [design], "forward")
    source = tmp_path / "interface.mlir"
    source.write_text(ir.print_generic(adapt_tile_panel(module.clone(), design)))
    baseline = compile(repo, source, tmp_path / "baseline")

    select_reuse(module, [edge], [edge["id"]])
    source.write_text(ir.print_generic(adapt_tile_panel(module, design)))
    request = tmp_path / "selection.json"
    request.write_text(json.dumps({
        "input_sha256": sha256_file(source),
        "trial_sha256": "b" * 64,
        "tile_reuse": [edge],
    }))
    monkeypatch.setenv("MERLIN_DISPATCH_SELECTION", str(request))
    paired = compile(repo, source, tmp_path / "paired")
    assert paired["selected_weight_residency"] == [edge["id"]]
    assert paired["dispatch_trial_sha256"] == "b" * 64

    for arm, record, count in (("baseline", baseline, 4), ("paired", paired, 3)):
        stage, = (row for row in record["stages"] if row["level"] == "isa")
        commands = (tmp_path / arm / stage["ir"]).read_text()
        assert commands.count('"gemmini_isa.mvin"') == count
        assert commands.count('"gemmini_isa.compute_preloaded"') == 2


def test_whole_program_projects_distinct_scoped_calls_and_keeps_control_on_host(tmp_path):
    from merlin.compiler.frontend import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared

    spec = Path(merlin.__file__).parents[4] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    repo = generate(spec, tmp_path / "repository", whole_program=True)
    text = matmul_program(16, 16, 16)
    prefix, body = text.split("    %zero", 1)
    body = "    %zero" + body.split("    func.return", 1)[0]
    prefix = prefix.replace("%rhs: tensor<16x16xi8>)", "%rhs: tensor<16x16xi8>, %flag: tensor<1xi1>)")
    text = prefix + """    %position = arith.constant 0 : index
    %condition = tensor.extract %flag[%position] : tensor<1xi1>
    %selected = scf.if %condition -> (tensor<16x16xi32>) {
""" + body + """      scf.yield %result : tensor<16x16xi32>
    } else {
""" + body.replace("%lhs, %rhs", "%rhs, %lhs") + """      scf.yield %result : tensor<16x16xi32>
    }
    return %selected : tensor<16x16xi32>
  }
}
"""
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"conditional": True}})
    source = tmp_path / "placed.mlir"
    source.write_text(lowered.text)
    output = tmp_path / "compiled"
    record = compile(repo, source, output)
    assert record["program_bindings"] == record["dispatch_lowerings"] == {
        "0": "gemmini_device_0", "1": "gemmini_device_1",
    }
    host = (output / record["host_graph"]).read_text()
    assert '"scf.if"' in host
    assert "gemmini_device_0" in host and "gemmini_device_1" in host
    device = ir.parse_stage((output / record["stages"][-1]["ir"]).read_text())
    assert [op.sym_name.data for op in device.ops] == ["gemmini_device_0", "gemmini_device_1"]
    receipt = json.loads((output / "program-schedule-lowering.json").read_text())
    assert receipt["program_schedule_sha256"] == lowered.program_schedule.sha256
