"""Emit a signed int8 matmul with int32 accumulation; no execution is implied."""

import argparse
from pathlib import Path

from merlin.api import compile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/build/matmul"))
    args = parser.parse_args()
    result = compile(Path(__file__).with_suffix(".mlir"), backend="gemmini", output=args.output)
    print(result.manifest)


if __name__ == "__main__":
    main()
