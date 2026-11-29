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
