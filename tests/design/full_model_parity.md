# PyTorch tests for historical full-model device groups

Each exported PyTorch module represents one recorded Gemmini call interface. The generator reads the operation, ABI layout, stride, padding and epilogue from the full-model donor's device signatures. ResNet convolutions take NHWC inputs and tap-major weights and use `torch.nn.functional.conv2d` with i32 accumulation. Fused exits take their own per-column fp32 scales, round to nearest even, apply ReLU and narrow to signed bytes. Dense and attention calls use widened `torch.mm` at their captured dimensions.

The suite checks two input sources independently.

- For fresh inputs, the generator supplies deterministic signed i8 tensors and i32 bias to each PyTorch export. The reference is the donor's separate interpreter for the exact archived interface MLIR, with wider arithmetic. It compares every output element, dtype and shape. The five device-bearing phases contribute 85 interfaces. SmolVLA action decode contributes zero.
- For recorded inputs, the grader reads the retained call manifests and verifies each numerical input and expected tensor against its content address. The 17 November ResNet50 visible/v00 record contains 54 calls across 41 symbols. The TinyLlama prefill record contains 22 calls across eight symbols. The output destination passed by the old imperative ABI supplies no PyTorch input. The grader compares every returned element to its retained expected tensor.

The retained runs use the November selected full-model interfaces. The paper's aggregate package count uses a different capture and grouping. The reports identify execution on the PyTorch CPU backend. The same-program Gemmini execution, host code around each call, and complete recurrent sessions require separate witnesses.

Run the suite with a PyTorch environment and the donor's NumPy interpreter dependencies installed. Select the November study directory containing `resnet-matched-boundaries-v1` and the phase-specific catalog directories. Set `MERLIN_FULL_MODEL_DONOR` to the full-model Merlin checkout at `e7df771e8d21a51d4a21a6eeaa50c1baa17a0006`. The tests check exact program, call and signature digests before execution.

```sh
GEMMINI_FULL_MODEL_STUDY="$TASK_DIR/private/model-study/20261117" \
MERLIN_FULL_MODEL_DONOR="$TASK_DIR/private/incremental-migration-20261128/references/merlin-full-model" \
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ATEN_CPU_CAPABILITY=default \
python -m pytest tests/design/full_model_replay_test.py \
    --basetemp "$TMPDIR/full-model-pytorch-results"
```

Per-phase `generated.json` reports and `graphs/*.txt` contain the fresh-input results and readable PyTorch programs. Each recorded-input test writes a separate `recorded.json` with its list of call ordinals, symbols and expected content addresses.
