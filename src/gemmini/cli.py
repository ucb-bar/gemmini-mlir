"""Small installed CLI over the same Gemmini Python compilation service."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="source prepared by Merlin, canonical Interface IR, or explicitly selected legacy input",
    )
    parser.add_argument("--output", type=Path, required=True, help="fresh compilation directory")
    parser.add_argument("--pipeline", choices=("interface", "direct", "source", "primitive"), default="interface")
    parser.add_argument(
        "--llvm-bin", type=Path, help="explicit LLVM tools for Interface/source/primitive object emission"
    )
    args = parser.parse_args(argv)
    if args.llvm_bin is not None and args.pipeline not in ("interface", "source", "primitive"):
        parser.error("--llvm-bin requires --pipeline interface, source or primitive")
    try:
        from merlin.api import CompileOptions, compile
        from gemmini import backend

        parameters = {"gemmini.pipeline": args.pipeline}
        if args.llvm_bin is not None:
            parameters["gemmini.llvm_bin"] = str(args.llvm_bin)
        result = compile(args.input, backend=backend, output=args.output, options=CompileOptions(parameters=parameters))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"gemmini-opt: {type(exc).__name__}: {exc}\n")
    print(result.directory / "compilation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
