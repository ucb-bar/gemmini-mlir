"""Generate a native backend for the selected raw Gemmini tile contract."""

from argparse import ArgumentParser
import json
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.scaffold import create


def generate(design_path, destination, *, placed=True, whole_program=False):
    design = load_design(design_path)
    if whole_program and not placed:
        raise ValueError("whole-program compilation requires standard placed MLIR")
    signature = virtual_tile_signatures(design).get("matmul")
    if (design.name != "gemmini" or signature is None or signature.mnk != (16, 16, 16)
            or (signature.element, signature.result, signature.transposed) != ("i8", "i32", False)):
        raise ValueError("the native Gemmini backend requires the raw DIM16 signed-byte mapping")
    mapping = design.software["mappings"]["matmul"]
    if design.memory(mapping["operand_storage"])["rows"] < 32:
        raise ValueError("the raw Gemmini mapping requires two scratchpad tiles")
    stages = {stage["role"]: stage for stage in mapping["stages"]}
    controls = {}
    for role, instruction in (("load_weights", "PRELOAD"), ("first_product", "COMPUTE_PRELOADED"), ("readout", "MVOUT")):
        stage = stages[role]
        if stage["instruction"] != instruction:
            raise ValueError(f"the native Gemmini backend requires {instruction} for {role}")
        values = {}
        for field in stage["controls"]:
            value = field.get("constant")
            if value is None and role == "load_weights" and field.get("selector") == "accumulate_destination":
                value = 0
            if value is None:
                raise ValueError(f"unbound Gemmini {role} selector in {field}")
            values[f"{field['register']}_{field['field']}"] = value
        controls[role] = values
    create(destination, target=design.name, flavor="xdsl", levels=None, design=design_path,
           input="merlin.placed" if placed else "merlin_iface", accepts=("dispatch",),
           host_compilation="merlin" if whole_program else "backend", outlined_dispatches=whole_program,
           tile_mappings=("matmul",))
    (destination / "compiler-provider.json").write_text(json.dumps({
        "schema": "merlin.oot.compiler_provider.v1", "target": design.name,
    }, indent=2) + "\n")
    (destination / "conversion/tile_to_isa/__init__.py").write_text(f'''"""Bind the installed Gemmini conversion to this repository's generated dialects."""

from conversion.tile_to_isa.raw_tiles import convert as lower
from ...dialect.isa.machine import catalog
from ...dialect.tile.tile import Tile

CONTROLS = {controls!r}


def convert(text):
    return lower(text, tile=Tile, catalog=catalog, dim={signature.mnk[0]}, controls=CONTROLS)
''')
    (destination / "conversion/isa_to_llvm/__init__.py").write_text('''"""Bind the installed RoCC lowering to the generated machine dialect."""

from compiler.compile_oot import finalize as record_trial
from conversion.isa_to_llvm.rocc import convert as lower
from ...dialect.isa.machine import Machine, catalog


def convert(text):
    return lower(text, machine=Machine, catalog=catalog)


def finalize(source, destination, record):
    record_trial(source, destination, record, package=__package__.partition(".")[0])
''')
    if whole_program:
        manifest = destination / "merlin-oot.json"
        config = json.loads(manifest.read_text())
        config.pop("tile_mappings")
        config["accepts"].remove("dispatch_tile")
        manifest.write_text(json.dumps(config, indent=2) + "\n")
        (destination / "conversion/input_to_tile/__init__.py").write_text('''"""Project the original program's verified raw sites into target tile functions."""

from compiler.compile_oot import program_tiles
from ...dialect.tile.tile import Tile


def convert_with_context(text, context):
    return program_tiles(text, context, Tile, ("matmul",))
''')
        with (destination / "conversion/isa_to_llvm/__init__.py").open("a") as stage:
            stage.write('''

def host_graph_with_context(source, device_llvm, context):
    from compiler.compile_oot import host_graph

    return host_graph(source, context)
''')
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--outlined-dispatches", dest="placed", action="store_true", default=True)
    boundary.add_argument("--legacy-dispatches", dest="placed", action="store_false")
    parser.add_argument("--whole-program", action="store_true", help="use Merlin's host ABI around independent raw DIM16 calls")
    args = parser.parse_args()
    print(generate(args.design, args.out, placed=args.placed, whole_program=args.whole_program))


if __name__ == "__main__":
    main()
