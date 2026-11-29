# Spec-derived matrix tests

Install the task's Merlin and model2MLIR packages. Select the Gemmini spec, matching header and functional simulator installation, and run the tests.

```sh
export MERLIN_DESIGN_SPEC=/path/to/merlin/examples/designs/gemmini/spec
export GEMMINI_HEADERS=/path/to/gemmini-rocc-tests
export RISCV_TOOLS=/path/to/riscv-tools
ATEN_CPU_CAPABILITY=default python -m pytest tests/design
```

Every matrix case in the application view runs through PyTorch, prepared MLIR, kernel object compilation, a command-class audit, and output comparison on Spike. Each case exercises a raw-i32 product, a fused bias, ReLU and scaled-i8 exit, and a two-plane widened PyTorch bmm. The C kernel receives the test arrays at invocation. The evaluator computes expected results independently.

To lower a captured program separately, use `python conversion/input_to_matrix/raw_matmul.py program.mlir --spec "$MERLIN_DESIGN_SPEC" --out kernel.c`. Supply the Gemmini headers when compiling the generated source.

## Replay the paper kernel study in PyTorch

Point `GEMMINI_PAPER_STUDY` at the frozen study directory containing `cases.json` and `fixtures/`. The runner verifies the catalog hash and each case's interface, operand and reference bytes. It reconstructs products from the operand names and scales in the manifest. Convolution uses PyTorch's integer `conv2d` with the archived NHWC image, packed HWIO weight, bias, padding and output layout. Shared operands are passed once, including for multi-output attention and projection cases.

```sh
python -m pytest tests/design/test_paper_cases.py
python tests/design/paper_cases.py --study "$GEMMINI_PAPER_STUDY" \
  --spec "$MERLIN_DESIGN_SPEC" --out "$TMPDIR/paper-replay" --native
```

The CLI accepts repeated `--case` selections and uses a fresh output directory. It writes the original interface MLIR, the exported ATen program, the converted MLIR, device candidate regions, and a comparison receipt per case. Eager PyTorch and the exported graph are both checked against every historical output tensor. The optional `--native` also compiles that MLIR through the host LLVM toolchain and checks the resulting machine code's outputs. Device execution requires a separate Gemmini backend run.

## Replay the October final campaign

The frozen roster has 158 entries. The test runners read each case's declared operation, operand bytes or stimulus, and historical reference. The 109 core entries include six model source checks and one required compiler refusal. The remaining entries cover 40 scalability capsules, three connected programs and six model phases. The 89-case timing study above has its own inputs and denominator.

From the task's Gemmini worktree, the following commands reproduce the local artifacts. The PyTorch environment includes model2MLIR, TorchAO, NumPy, safetensors and PyYAML. The native-host checks also use the task's LLVM installation.

```sh
export TMPDIR="$(realpath ../.tmp)"
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/work/merlin/toolchains/llvm-a47bddcc/install/bin:$PATH"
history=/work/merlin/tasks/el4-grader-throughput-20261024/merlin/out
campaign="$history/runs/gemmini/phase1/cca-coverage-20261029-cca-exo-r3"
calibration="$history/runs/gemmini/phase1/fresh10-tooling-20261028-r5-no-reference-kernels"
framework="$history/build/run-frameworks/9c75aa8c0e02"
instrument=/work/merlin/tasks/phase1-harness-v2/out/fire-aligned-spike-30mhz/runtime
backend_python=/work/merlin/tasks/gemmini-shared-phase1-20261021/.tmp/phase1-runtime-v1/venv/bin/python
py="$(realpath ../.tmp/m2m-frontend/venv)/bin/python"
out="$(mktemp -d "$TMPDIR/october-replay-XXXXXXXX")"
export PYTHONPATH="$(realpath ../model2mlir):$(realpath ../merlin/src)"
"$py" tests/design/campaign_core.py --campaign "$campaign" --framework "$framework" \
    --backend-python "$backend_python" --native --out "$out/core"
"$py" tests/design/campaign_fused.py --run "$campaign" --calibration-run "$calibration" \
    --out "$out/fused" --native
PYTHONPATH="$framework/src:$framework/packages/merlin-experiments/src:$PYTHONPATH" \
    "$py" tests/design/campaign_scale.py --campaign "$campaign" --out "$out/scale" --mlir
"$py" tests/design/campaign_models.py "$campaign" "$out/models" --diagnose-silu
"$py" tests/design/campaign_spike.py --campaign "$campaign" --framework "$framework" \
    --instrument "$instrument" --calibration-run "$calibration" --out "$out/spike"
"$py" tests/design/campaign_report.py --campaign "$campaign" --core "$out/core" \
    --fused "$out/fused" --scale "$out/scale" --models "$out/models" --spike "$out/spike" \
    --out ../merlin/out/design-derivation/historical-replay/campaign
```

The report joins on the original group and obligation ID and rejects duplicate or missing rows. Each row links to its October grade and fresh PyTorch comparison. Integer layer checks cover ties, saturation, bias order, per-column scaling, branching, state-setting preludes, batched products and returned layouts. The refusal test checks both the requested arithmetic in PyTorch and the reason returned by the frozen compiler. Each model phase includes the saved weights, scales and inputs for one invocation. The source, native-host and simulator receipts support different claims about that program. [Scalability fixtures and reference provenance](campaign_scale.md)

### The earlier 159-core roster

The October 26 `fresh4` and `fresh5` runs selected the same 159 core capsules. Their numerical fixtures have a common fingerprint, and the runner retains the historical status from each run. The October 29 final roster shares 100 of their case IDs. Use the same PyTorch and compiler environments as above.

```sh
"$py" tests/design/campaign_early.py \
    --fresh4 "$history/runs/gemmini/phase1/gemmini-open-compiler-20261026-fresh4" \
    --fresh5 "$history/runs/gemmini/phase1/gemmini-open-compiler-20261026-fresh5" \
    --framework "$history/build/run-frameworks/34601c689378" \
    --backend-python "$backend_python" --out ../merlin/out/design-derivation/historical-replay/october-26-core
```

### Representative sections from a captured application

Use a study from `merlin design capture` with its stored bundle and prepared phase. This example selects up to three signed matrix products followed by a float cast, preferring different M/K/N shapes. It evaluates the parent phase on its recorded arguments, saves both operands and both results at each site, and checks them against PyTorch, the exported program and model2MLIR. The phase and workload come from the application's declarations. The section pattern lives in the test producer.

```sh
"$py" tests/design/workload_sections.py ../merlin/examples/designs/gemmini/spec \
    "$study" model "$TMPDIR/resnet50-sections" --count 3 --seed 1
```

Run `"$py" -m pytest "$TMPDIR/resnet50-sections/test_sections.py"` to replay the materialized tests. Each `op-*/` directory contains the reloadable PyTorch export, ATen listing, MLIR and the four tensors. The `sections.json` manifest links the parent operation indices, ATen sites and hashes to the captured model. These tests run on the host.
