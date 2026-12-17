"""Bind a measured convolution schedule policy to fresh placed window geometry."""

from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.placement.timing_policy import choose, freeze

from conversion.input_to_matrix import direct_conv, rolling_conv


def identity(design):
    from . import mixed

    return {"design_sha256": design.sha256, "implementation_sha256": {
        Path(module.__file__).name: sha256_file(module.__file__) for module in (mixed, direct_conv, rolling_conv)
    }}


def features(conv, design, mapping, *, narrowed):
    window = conv.window
    tile_m, tile_n, tile_k = design.software["mappings"][mapping]["tile"]
    n, _, w, c = window.input_shape
    oh, ow = window.output_spatial
    # Keep arithmetic, transfer pattern, and tail class exact. Generalize bounded
    # spatial extents within the same working-set regime and mapping.
    return {
        "contract": [mapping, narrowed, window.kernel, window.stride, window.dilation,
                     window.padding, n, c, conv.filters, conv.transpose_output],
        "tails": [oh % tile_m, ow % tile_m, c % tile_k, conv.filters % tile_n],
        "height": oh,
        "width": ow,
        "row_bytes": w * c,
    }


def select(policy, design, conv, mapping, *, narrowed, baseline, legal):
    return choose(policy, identity(design), features(conv, design, mapping, narrowed=narrowed),
                  baseline=baseline, legal=legal)


def main():
    from argparse import ArgumentParser

    from merlin.oot.grading.measurement import read

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.01)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("select a fresh policy output path")
    training = [read(path)["policy_sample"] | {"split": "train"} for path in args.training]
    write_pretty_json(args.out, freeze(training[0]["identity"], training, margin=args.margin))


if __name__ == "__main__":
    main()
