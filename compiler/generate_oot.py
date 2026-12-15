"""Generate a native backend for the selected raw Gemmini tile contract."""

from argparse import ArgumentParser
import json
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.scaffold import create


def generate(design_path, destination, *, placed=True):
    design = load_design(design_path)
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
           input="merlin.placed" if placed else "merlin_iface", accepts=("dispatch",))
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
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--outlined-dispatches", dest="placed", action="store_true", default=True)
    boundary.add_argument("--legacy-dispatches", dest="placed", action="store_false")
    args = parser.parse_args()
    print(generate(args.design, args.out, placed=args.placed))


if __name__ == "__main__":
    main()
