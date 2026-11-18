"""Build an explicitly selected example kernel with native LLVM tools.

The ordinary compiler entry consumes Merlin Interface IR; this explicit example exposes builder
options for inspecting preserved device implementations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gemmini.conversion.native import compile_module
from gemmini.lower.primitive.dense.kernel import GoldenGemm, Shape
from gemmini.lower.primitive.residual.identity import build as build_resadd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel", choices=("gemm", "resadd"), required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--output-dtype", choices=("i8", "i32"), default="i8")
    ap.add_argument("--bm", type=int, default=4)
    ap.add_argument("--bn", type=int, default=4)
    ap.add_argument("--bias", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--relu", action="store_true")
    ap.add_argument("--wide-store", action="store_true")
    ap.add_argument("--reuse-b", action="store_true")
    ap.add_argument("--cache-b", action="store_true")
    ap.add_argument("--cache-a", action="store_true")
    ap.add_argument("--pipeline-m", action="store_true")
    ap.add_argument("--wide-a", action="store_true")
    ap.add_argument("--wide-b", action="store_true")
    ap.add_argument("--llvm-bin", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    args = ap.parse_args()
    if args.kernel == "gemm":
        if args.k is None:
            ap.error("gemm requires --k")
        module = GoldenGemm(
            Shape(
                args.m,
                args.n,
                args.k,
                output_dtype=args.output_dtype,
                bm=args.bm,
                bn=args.bn,
                bias=args.bias,
                scale=args.scale,
                relu=args.relu,
                wide_store=args.wide_store,
                reuse_b=args.reuse_b,
                cache_b=args.cache_b,
                cache_a=args.cache_a,
                pipeline_m=args.pipeline_m,
                wide_a=args.wide_a,
                wide_b=args.wide_b,
            )
        ).build()
    else:
        module = build_resadd(args.m, args.n, output_scale=args.scale, relu=args.relu)
    print(json.dumps(compile_module(module, args.llvm_bin, args.workdir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
