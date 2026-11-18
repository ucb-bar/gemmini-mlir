"""Inspect the preserved direct-source whole-program compatibility callbacks.

This example intentionally uses historical source matching. Normal compilation
uses Merlin preparation and the canonical Interface boundary (see matmul.py).
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from merlin.compiler.partition.callback_regions import DeviceArtifact
from gemmini.adapter import (
    lower_whole_program,
    materialize_combined_llvm_dialect,
    whole_program_command_buffer,
)
from gemmini.machine.isa import DATA_ROOT


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=DATA_ROOT / "mixed_program_plan.schema.json")
    parser.add_argument(
        "--host-optimization", choices=("baseline", "scalar_loops", "bounded_rne", "bounded_rne_fused"), default=None
    )
    parser.add_argument("--scalar-window-reductions", action="store_true")
    parser.add_argument("--reuse-device-kernels", action="store_true")
    args = parser.parse_args()
    from gemmini.patterns.regions import source_to_buffer
    from gemmini.lower.pipeline import compile_buffer
    from merlin.development.targetgen.oot_starterkit.plan import validate_mixed_program_plan

    def compile_device(request):
        command_buffer, text = compile_buffer(
            source_to_buffer(request.source_text),
            symbol=request.symbol,
            target_output=request.workdir / "device.gemmini.mlir",
        )
        output = request.workdir / "device.mlir"
        output.write_text(text)
        return DeviceArtifact(output, request.symbol, command_buffer=command_buffer)

    source = args.source.read_text()
    features = ["scalar_window_reductions"] if args.scalar_window_reductions else []
    result = lower_whole_program(
        source,
        args.workdir,
        compile_device,
        host_optimization=args.host_optimization,
        reuse_device_kernels=args.reuse_device_kernels,
        lower_options={"features": features},
    )
    module = materialize_combined_llvm_dialect(result)
    buffer = whole_program_command_buffer(result)
    verdict = validate_mixed_program_plan(
        source, buffer, module.read_text(), schema_path=args.schema, lowered_abi=result.stats["adapter_lowered_abi"]
    )
    (args.workdir / "command_buffer.json").write_text(json.dumps(buffer, indent=2))
    (args.workdir / "preflight.json").write_text(json.dumps(verdict, indent=2))
    print(
        json.dumps(
            dict(
                module=str(module),
                device_regions=len(result.device_artifacts),
                host_recipe={
                    key: result.stats.get(key)
                    for key in ("tensor_preparation_cse", "static_arena", "scalar_window_reductions")
                },
                **verdict,
            ),
            indent=2,
        )
    )
    if not verdict["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
