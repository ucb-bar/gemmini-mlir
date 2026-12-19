# Full-model accelerator backend optimization

This development branch contains the numerical fixes and general scheduling improvements evaluated after the paper's Exo-assisted compiler. It preserves the existing compiler defaults. Select a measured configuration explicitly using the [reproduction guide](compiler/benchmarks/full_models/README.md).

| Configuration | Measured workload | Complete-model FireSim cycles |
| --- | --- | ---: |
| combined-v3 | ResNet-50, original common controller | 42,161,644 |
| full-v1 | TinyLlama, 128-token prefill and 32 greedy decode steps | 25,565,477,501 |

These are kernel-provider comparisons with the same original host controller and numerical program per model. They are separate from experiments that compile the full host program through Merlin. Each configuration has its own source inventory and results. The combined-v3 ResNet result does not establish a TinyLlama result for that configuration.

The original paper compiler remains on `paper/refinement/exo-kernels-4plus4h`. Existing records directly under `experiment/` describe that historical compiler, not the modified compiler on this branch. New measurements and exact configuration inventories are under [experiment/full-model-optimization](experiment/full-model-optimization). Historical documents retained inside exported compiler snapshots are provenance records, not current release instructions.

No weights, reference tensors, private controllers, or large execution artifacts are included in this repository. The guide identifies required external inputs and their expected hashes. Functional Spike checks establish numerical behavior. Performance numbers above come from FireSim, not retired-instruction counts.

## Merlin experiment preparation

With this repository on `PYTHONPATH` in the Merlin environment, generate the
native backend for the spec's unseeded signed-i8, i32-readout DIM16 tile.

```sh
python -m compiler.generate_oot --design /path/to/gemmini/spec --out out/gemmini-oot
merlin oot check out/gemmini-oot --design /path/to/gemmini/spec
merlin oot compile out/gemmini-oot /path/to/interface.mlir --out out/compiled
```

The generated repository contains the dialects and bindings from the selected spec.
Its conversion entries import the implementations from this checkout's `conversion/`
tree. Merlin resolves the checkout from `MERLIN_GEMMINI_OOT_SOURCE` or the sibling
`gemmini-mlir` directory when compiling or replaying a generated repository.

The generated ISA uses scratchpad move-ins, weight preload, a product and
full-accumulator move-out. A checked residency edge between consecutive tiles may
reuse the weight in scratchpad and skip its second move-in. Merlin Notebook 02
links the original PyTorch panels, ISA and LLVM stages, and Spike and Verilator
checks for each schedule.

### Mixed host and device baseline

Compile a placed static interface with host tensor operations and rank-two
or rank-three Gemmini dispatches:

```sh
python -m conversion.input_to_matrix.mixed path/to/interface.mlir \
  --design examples/designs/gemmini/spec --out out/gemmini-mixed
```

The compiler lowers the host graph through LLVM and emits signed INT8 products
with a completion fence. It accepts full i32 readout, broadcast accumulator
bias, and an INT8 scaled readout with optional ReLU. Other operations follow
their placement in the input graph. The generated
`forward.o` uses Merlin's synchronous bare-pointer ABI. Link it with the Merlin
RV64 host support and use the capture's bound weight layouts. The build receipt
`mixed.json` records the input and artifact hashes, each device call and its shape,
and the static host scratch requirement.

Rank-three dispatches lower to a loop over batch planes. For example, Merlin's
shared-KV placement packs each group's query rows into one plane. The optional
`--schedule retain_weights` reuses RHS tiles across the rows within a plane
when the accumulator can hold every live output row tile. Compare it with
`stream_tiles` using the same capture and timing engine.

The experimental `--dense-panels --facts PATH` option tries two scratchpad
windows for an outlined, zero-seeded rank-two signed INT8 product with an INT32
result. It uses the matching `facts-v6.json` from the `fire-aligned-30mhz` RTL
capture referenced by [the ordering receipt](compiler/backend/conv_ordering.json).
The compiler checks the selected design, scratchpad and accumulator geometry,
queue limits, and the four disjoint load/execute dependencies. The generated
routine uses Gemmini's weight-stationary mode and a full platform fence at each
verified completion boundary. It assumes that this platform's RV64 fence drains
Gemmini and makes host results visible.

```sh
python -m conversion.input_to_matrix.mixed path/to/placed.mlir \
  --design examples/designs/gemmini/spec --out out/gemmini-dense-panels \
  --dense-panels --facts path/to/facts-v6.json
```

Merlin ranks feasible blocks by operand bytes and verifies at most eight
candidates. The existing matrix routine handles a single K panel, unsupported
arithmetic, missing facts, and exhausted searches. `mixed.json` records the
selection or fallback, and `command-scf-lowering.json` links each emitted
two-window plan and the SCF that the backend consumed. The selection uses a
traffic estimate. Its speedup depends on the shape and runner.

The paired replay checks the selected ELF's command operands and fences on
functional Spike, then records timing separately under the pinned observer.

```sh
python tests/integration/dense_panels.py --design examples/designs/gemmini/spec \
  --facts path/to/facts-v6.json --out out/gemmini-dense-panels-replay
```

Use `--dense-panel-policy PATH` to require a frozen timing preference instead of
requesting every legal overlap. The policy is separate from RTL qualification,
and the compiler still checks the selected schedule before emitting it. The
first measured class is an isolated raw entry dispatch with fixed K and N,
fixed primitive tile counts and tail pattern, and bounded M. The compiler
retains `stream_tiles` if the class or implementation changes or facts are
unavailable. The compile receipt records the canonical policy SHA-256.

```sh
python tests/integration/dense_panels.py --qualify-policy \
  --design examples/designs/gemmini/spec --facts path/to/facts-v6.json \
  --out out/gemmini-dense-panel-policy
python -m conversion.input_to_matrix.mixed path/to/placed.mlir \
  --design examples/designs/gemmini/spec --out out/gemmini-policy-compile \
  --facts path/to/facts-v6.json \
  --dense-panel-policy out/gemmini-dense-panel-policy/frozen-panel-policy.json
python tests/integration/dense_panels.py \
  --verify-policy out/gemmini-dense-panel-policy/qualification.json
```

Qualification alternates the two arms, repeats each pair, then confirms the
winner with fresh simulator processes. Every process warms the program once
and measures the subsequent complete invocation. The qualification receipt pins
the source, policy and independent timing and command artifacts. You can edit a
local policy, but that changes its digest and the previous qualification no
longer applies.

Use `--schedule stream_tiles_drained` to wait after every raw matrix tile
writeback before issuing subsequent loads or stores. It keeps the same tile
traversal, DMA ranges, and output ABI as `stream_tiles`. Each tile has a full
completion fence, including the last one. This selection is available for
materialized convolution products as well. It provides a conservative
comparison when a timing provider cannot model overlapping masked writes
and other cache requests.

For placed shared-weight groups with raw INT32 outputs, `--shared-rhs panels`
uses Merlin's checked full-K weight panels. The compiler derives their width
from the scratchpad budget and keeps the original host tensor strides. Each
panel completes before its local rows can be reused. The `stream` default also
reuses RHS tiles across consumers. Use `--facts PATH` to test ordered staging
and compute phases when the supplied RTL facts match the backend's
[ordering evidence](compiler/backend/conv_ordering.json). A different facts
document keeps the fully drained panel schedule. The receipt records which
phase checks were available and which schedule ran.

`--shared-rhs row-joined --facts PATH` tries one physical row tile for multiple
independent raw signed projections that share an RHS. It retains the original
argument order and separate outputs. The case must fit disjoint full-K LHS and
RHS operand views and a private accumulator. Merlin checks the dense reduction,
the partial-row DMA footprints and each counted completion scope. The backend
uses the regular shared-RHS stream when the geometry or selected RTL facts do
not admit this route. `mixed.json` records the selected route and its proof.

### Rolling convolution

Use `--convolution rolling` with standard placed MLIR containing a checked
`direct_convolution` dispatch. It stages a padded input-row ring in scratchpad,
then issues strided mesh reads over source rows reused by later output rows.
The plan requires vertical tap reuse, one bank for the ring and disjoint storage
for a complete weight panel. The compiler verifies `rolling-*.mlir` with
Merlin's Z3-dependent checker, fences before consuming and recycling the ring,
and records the physical buffers and proof in `mixed.json`.
Windows without a viable ring use the fenced direct schedule and record the
reason under `schedule_fallback`. Invalid proof or source binding fails compilation.

`--convolution rolling_grouped` stages the union of multiple output rows before
one transport fence. The group width follows the declared bank capacity, the
strided source geometry and the space required by the original weight panel.
Every consumer still fences before reusing accumulator rows. Selection is
explicit because cycle benefits differ by geometry.

To select empirically for a new placed program, supply independent PyTorch
input and golden arrays in ABI order:

```sh
python -m conversion.input_to_matrix.mixed interface.mlir --design "$MERLIN_DESIGN" \
  --tune-convolution inputs.npz goldens.npz --out out/window-tuning
```

The command compares the direct-overlap baseline with each admitted rolling
schedule, repeats the trials in alternating order and confirms a proposed
winner in fresh paired runs. The report links the ordinary compiler artifact,
input and golden digest, pinned simulators, counter scope and command checks.
The command check uses the physical buffers of the verified native call. For
example, a captured NCHW input and OIHW weights are transposed to NHWC and HWIO
before the call. The tuner rechecks that host graph and its symbol bindings
against the placed program, and records the proof and physical port shapes.
Unsupported or unmeasured schedules leave the baseline selected unless a
different schedule completes a successful comparison and confirmation. The
measured result applies to one placed program and timing scope. Compilation
with an explicit schedule remains independent of timing.

From the Merlin checkout, run the paired PyTorch and Gemmini execution with
a Python environment providing PyTorch, model2MLIR and `z3-solver`:

```sh
PYTHONPATH="src:../gemmini-mlir" python ../gemmini-mlir/tests/integration/rolling_window.py \
  --design examples/designs/gemmini/spec --out out/rolling-window
```

From this checkout, the boundary test pairs both schedules on the same
standard MLIR graph and checks every output on pinned Annotated Spike. The
optional facts file enables a third arm with ordered phases.

```sh
PYTHONPATH=. python tests/integration/shared_panels.py \
  --design "$MERLIN_DESIGN" --out out/shared-panels --facts "$GEMMINI_RTL_FACTS" --row-join
```

For dense 2-D convolution, `--convolution direct` recovers the input windows
from affine maps or the frontend's static slice-and-concat graph. It keeps
weight panels in the scratchpad when they fit and issues moves from the image.
The scheduler handles padding, stride, dilation, and incomplete tiles. It fuses
a single-use i32 channel bias and signed-byte saturation when their index maps
and scalar expressions match. Floating-point epilogues follow the host graph.
Use `--convolution im2col` to measure the packed-matrix alternative on the same
inputs. The receipt records the path selected for each dispatch.

The mixed entry is separate from the generated tile-to-ISA OOT pass chain. The
current baseline accepts dispatches with materialized outputs. It supports
one invocation at a time and uses a fixed scratch arena. The captured
projection bottleneck and ResNet-50 whole-phase checks in Merlin link this
artifact together with independent PyTorch expected outputs.

To apply a reusable compiler plan to a PyTorch capture bundle, use the same
entry point with the bundle and `--plan`:

```sh
python -m conversion.input_to_matrix.mixed path/to/bundle --plan path/to/plan.json \
  --design examples/designs/gemmini/spec --out out/gemmini-compiled
```

Merlin selects the schedule from the current IR. A selected `direct_convolution`
dispatch consumes the source image, and a selected `retain = "rhs"` dispatch
loads one weight panel for multiple products with independent output stores.
The output includes the dispatch search, the native object, and verified
standard MLIR with private `func.func` definitions and `func.call` sites
carrying placement metadata. Use `--legacy-dispatches` or
`--structured-dispatches` to replay archived formats.
## Compiling a placed program with independent raw device calls

Pass `--whole-program` to `python -m compiler.generate_oot` when the provider
will receive outlined standard MLIR containing host operations and raw DIM16
device sites. The generated repository projects the checked sites into named
tile functions, lowers them through ISA and LLVM, and returns the canonical
host graph to Merlin for assembly. The host retains its original control flow.
This mode requires materialized results and independent calls. Use the original
raw tile entry for explicit scratchpad residency between tiles.


### Validate a raw tile compilation

Merlin's `oot validate-translation` loads
[`verification/translation.py`](verification/translation.py) from this
maintained checkout on the grading host. It checks the placed tensor ports,
Gemmini tile and ISA IR, the LLVM command sequence, and the register operands
of the emitted RV64 object. Lean checks the
[raw DIM16 state model](verification/TileSchedule.lean) and signed arithmetic.
Provide the matching CIRCT facts, command bindings and pinned LeanMLIR checkout.
This verifier covers straight-line unscaled signed tile products and admitted
adjacent weight reuse. The hardware command and fence semantics are premises
checked independently by runner evidence.
