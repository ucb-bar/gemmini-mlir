"""Inspect the explicit primitive compatibility route without native tools.

Use matmul.py for normal source -> Merlin Interface -> Gemmini compilation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gemmini.conversion.typed import compile_typed
from gemmini.lower.primitive.dense.kernel import GoldenGemm, Shape


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llvm-bin", type=Path)
    args = parser.parse_args()
    module = GoldenGemm(Shape(16, 16, 32, output_dtype="i32")).build()
    result = compile_typed(module, output=args.output, llvm_bin=args.llvm_bin)
    print(result.manifest)


if __name__ == "__main__":
    main()
