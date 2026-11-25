# Checking candidate schedules

`conv_uniform_readout.py` compares the original convolution readout with direct scaled stores when every output-column tile has one scale. `shared_projection.py` compares independent matrix products with a checked schedule that reuses their common left operand. Both compile the supplied interface programs, link the emitted objects into bare-metal executables, and compare every output element against independently computed results.

The initial replay uses functional Spike for correctness. Its guest `mcycle` values are instruction proxies and must not select a schedule. A passing replay establishes numerical agreement, not a performance improvement. The result records `performance_selection_eligible=false` for this reason.

Use the calibrated annotated Spike configuration to compare modeled cycles. Select its exact observer, model, and ordered functional and timing libraries together. Bind each timing window to the actual executable, inputs, and counter instruction addresses. Read `estimated_cycles` from the observer's JSON report. Annotated Spike does not replace the guest cycle counter. Require numerical agreement between functional and annotated execution, complete timing, and a supported calibration domain before using the estimate to rank candidates. An unknown estimate remains unknown.

Confirm improvements with FireSim using the same executable objects, inputs, numerical checks, and timed boundaries for both schedules. Retain each variant's first call separately and compare warm calls with balanced execution order. These focused executables measure kernel calls. End-to-end model performance requires timing the complete model, including host work, transfers, and synchronization.

`CONV_UNIFORM_COLUMN_PANELS=direct` enables the experimental convolution route. It requires identical scale bits within each aligned output tile, preserves the original reduction and synchronization, and falls back when the proof or storage conditions fail. Its default remains `off` while model-level cycle measurements are pending.

`standalone_pool.py` checks the standalone `MAXPOOL2D` numerical contract through compiled device code. It tests scalar gains of 0, 0.5, 1 and 2, negative inputs, half-even rounding, saturation, a channel tail, and mixed or fully padded windows. Expected values are computed independently of the compiler and cross-checked against the command reference. Run it separately with `POOL_STRIPES=off` and `POOL_STRIPES=on` in retained compiler copies:

```sh
"$PYTHON" compiler/benchmarks/standalone_pool.py \
  --compiler "$COMPILER_COPY" --host-package "$HOST_PACKAGE" \
  --output "$FRESH_REPLAY"
```

For standalone pooling, the input and output can use different integer scales. The backend first converts the real input through accelerator readout, then pools with the declared output-domain padding. Scaling the padding itself can change fully padded windows. Convolution-plus-pool lowering has a different boundary: its producer already performs the conversion, so that path must not apply the scale twice. The identity-scale standalone route needs no conversion buffer.

`elementwise_batches.py` checks standalone `MOVEMENT`, `RESIDUAL_ADD` and `BIAS_ADD` lowering through compiled device code against independent scalar references on random data, including saturation, i8 and i32 readout, row and column tails, a broadcast bias with i32 wrap, and same-base in-place calls (`Y == A` or `Y == B`) through a small C wrapper. `--provider` adds supplied interface files by name. Run it once per retained compiler copy with `ELEMENTWISE_BATCHES=off` and `on`. The `on` schedule keeps every completion it needs (seed loads, accumulating loads and readouts each drain before the next phase or slot reuse) and only removes per-tile drains; whether that is faster must be measured on FireSim, not inferred from Spike counters.

`strided_gather.py` checks `POINTWISE_STRIDED_GATHER=on`: unpadded non-unit-stride 1x1 convolutions lowered as dense products whose LHS rows are the sampled input pixels, moved in per exact affine run. Built-in synthetic shapes cover batch > 1, odd widths, anisotropic strides, a widened affine period (stride (1,2) on an even width), a zero-seed short reduction and full i32 readout; `--provider` adds supplied interfaces by name. Every output element is compared with an independent numpy strided-slice reference that must first agree with the command reference. Spike counters are functional proxies only.

`ELEMENTWISE_ORDERING=tracked` (with `ELEMENTWISE_BATCHES=on`) keeps the seed-to-accumulate drain but lets the recorded accumulator overlap waits order each epoch's last loads before its readouts and its readouts before the next epoch's loads. Run `elementwise_batches.py` on that compiler copy as well. `elementwise_tracked_probe.py` replays the pinned dispatch-unit derivation (same generic HW and reader as `backend/conv_ordering.json`) with the actual descriptor words, including accumulate and full-readout bits, tails and the real configuration prelude. Spike executes commands in order and cannot exercise these waits; only FireSim measures whether the schedule is faster.
