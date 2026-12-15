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
from merlin.oot.grading.probe import compile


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
