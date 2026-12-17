"""Acknowledge a dispatch experiment after checking the emitted weight DMAs."""

from importlib import import_module
import json
import os
from pathlib import Path

from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.parser import Parser

from merlin.common.digest import is_sha256, sha256_file


def _program(source, context):
    from merlin.contracts import load_design
    from merlin.oot.placement import PlacedProgram

    program = PlacedProgram(source, load_design(context["designs"]["gemmini"]))
    if context["program_schedule"] != program.schedule.record():
        raise ValueError("compile context must bind the actual placed schedule")
    return program


def _symbols(program):
    return {str(row["index"]): f"gemmini_device_{row['index']}" for row in program.contracts()}


def program_tiles(source, context, tile, raw_dispatch_mappings):
    from merlin.oot.repository.tile_import import import_program_tiles

    program = _program(source, context)
    return import_program_tiles(program, tile, raw_dispatch_mappings, _symbols(program).values())


def host_graph(source, context):
    program = _program(source, context)
    symbols = _symbols(program)
    for index, symbol in symbols.items():
        program.bind(int(index), symbol)
    host, required = program.host_graph()
    return host, required, symbols


def finalize(source, destination, record, *, package):
    if not (request_path := os.environ.get("MERLIN_DISPATCH_SELECTION")):
        return
    request = json.loads(Path(request_path).read_text())
    trial = request["trial_sha256"]
    if not is_sha256(trial) or sha256_file(source) != request["input_sha256"]:
        raise ValueError("native Gemmini trial must bind this exact interface")
    if request.get("regions") and request.get("tile_reuse"):
        raise ValueError("ordinary dispatches cannot request bound-tile residency")

    tile_dialect = import_module(f"{package}.dialect.tile.tile").Tile
    machine = import_module(f"{package}.dialect.isa.machine").Machine
    ctx = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, func.Func, llvm.LLVM, tile_dialect, machine):
        ctx.load_dialect(dialect)

    stages = {entry["level"]: destination / entry["ir"] for entry in record["stages"]}
    tiles = Parser(ctx, stages["tile"].read_text()).parse_module()
    applied = [{key: value.value.data if isinstance(value, builtin.IntegerAttr) else value.data
                for key, value in row.data.items()}
               for row in tiles.attributes.get("merlin.tile_reuse", tiles.attributes.get(
                   "merlin_iface.tile_reuse", builtin.ArrayAttr([])))]
    if applied != request.get("tile_reuse", []):
        raise ValueError("Gemmini residency request differs from the accepted tile IR")
    count = sum(op.name == "gemmini_tile.matmul" for op in tiles.walk())
    isa = Parser(ctx, stages["isa"].read_text()).parse_module()
    incoming = [op for op in isa.walk() if op.name == "gemmini_isa.mvin"]
    activations = sum(op.attributes["rs2_destination_row"].value.data == 0 for op in incoming)
    if activations != count or len(incoming) != 2 * count - len(applied):
        raise ValueError("the Gemmini ISA does not implement the requested weight residency")
    record.update(dispatch_trial_sha256=trial, selected_weight_residency=[row["id"] for row in applied])
