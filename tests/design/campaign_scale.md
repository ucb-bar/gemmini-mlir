# Frozen scalability and connected-program PyTorch checks

The October 29 Gemmini campaign selected 40 scalability capsules and three connected programs. Every row had a deadline skip in the archived final grader. The replay records that verdict next to the new source-level numerical result and checks every output's shape, dtype and elements at zero tolerance.

For the scalability capsules, the suite authenticates the frozen roster and each original capsule against its selection digest. It loads retained input tensors when present and uses the campaign's original deterministic stimulus function for the other operands. It checks 23 sets of retained goldens and regenerates 17 with the historical independent integer evaluator. The PyTorch programs cover matrix products, convolutions, quantized epilogues, attention, residual and sibling chains, and a host XOR between contractions. Four fixtures have positional linalg bodies. Their PyTorch transcriptions bind to the exact region SHA and check all live outputs.

The connected-program capsules contain full prepared ATen graphs for grouped attention and its KV cache, repeated inference with four outputs, and a residual convolution block. The graph reader rebuilds the FX dataflow from the saved operations, edges and typed arguments. It checks the captured inputs, weights, trace and complete typed reference against the source receipt. Each program's expected outputs come from the independently recorded integer-reference file.

Run the portable host-island example with PyTorch, NumPy, PyYAML, safetensors and pytest installed.

```sh
python -m pytest tests/design/campaign_scale_test.py -k host_island
```

For all 43 cases, set `GEMMINI_FROZEN_CAMPAIGN` to the directory containing `joint_final_coverage/coverage.json` and `private_corpus_input/scalability`. Add the October evaluator's `src` and `packages/merlin-experiments/src` to `PYTHONPATH`. The runner checks the SHA-256 of the original evaluator, tensor implementation, command buffer and deterministic input generator. For `--mlir`, install the migration branch of model2MLIR in the same PyTorch environment.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ATEN_CPU_CAPABILITY=default \
python tests/design/campaign_scale.py --campaign "$GEMMINI_FROZEN_CAMPAIGN" \
    --out "$TMPDIR/campaign-scale" --mlir
```

`report.json` gives the historical status, reference source, new numerical verdict, operand digests and per-output mismatch counts for each row. Each case also produces a readable exported PyTorch graph. The optional frontend check emits MLIR, verifies it, counts opaque calls and executes the frontend's exported PyTorch module. The recorded outputs establish numerical agreement at the framework boundary. Device placement, device execution and timing require their own checks.
