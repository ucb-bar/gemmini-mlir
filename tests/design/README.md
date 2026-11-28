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
