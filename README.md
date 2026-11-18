# Gemmini backend for Merlin

Merlin captures programs, matches source operations, chooses fusion and device
regions, and produces canonical Merlin Interface IR. This package lowers an
admitted Interface region to Gemmini operations and target artifacts. It owns
Gemmini legality, target schedules, instruction encoding and ABI adaptation.

All backends use one selected Merlin installation. This repository has no embedded
Merlin SDK or separate host compiler.

Use the coordinated
[Merlin `refactor/repository-layout`](https://github.com/ucb-bar/merlin/tree/refactor/repository-layout)
and [Gemmini `refactor/architecture`](https://github.com/ucb-bar/gemmini-mlir/tree/refactor/architecture)
branches for this integration. They contain source reorganization and Interface
boundary changes; the coverage and deferred execution qualification below still apply.

## Compile a region

Install the coordinated Merlin checkout and this package in Python 3.12+:

```sh
python -m pip install -e /path/to/merlin[compiler,verify,targetgen]
python -m pip install -e .
gemmini-opt examples/matmul.mlir --output out/build/matmul
```

The same path is available from Python:

```python
from pathlib import Path
from merlin.api import compile

result = compile(Path("examples/matmul.mlir"), backend="gemmini",
                 output=Path("out/build/matmul-python"))
```

The normal compilation boundary is:

```text
source program
  -> Merlin source matching, fusion and partitioning
  -> canonical interface.matmul + interface.commit
  -> Gemmini target conversion and scheduling
  -> typed Gemmini IR
  -> LLVM dialect and optional native artifacts
```

`merlin.compiler.lower.interface` owns source-to-Interface conversion.
`gemmini.conversion.from_interface` owns Interface-to-Gemmini conversion.
The default backend receives `Source(kind="merlin.interface.v1")`, never raw
linalg or the historical `merlin_iface` grammar. Merlin's public compile service
prepares ordinary source inputs before invoking it.

The normal implementation accepts a complete static signed-i8 GEMM function,
including equal-batch rank-3 GEMM, with zero-initialized wrapping i32 accumulation.
It returns raw i32 or an admitted signed-i8 readout: ordered uniform binary32
scaling, nearest-even rounding, saturation and optional ReLU, or exact integer
saturation. The numerical contract and dense row-major layout are explicit.
Immutable f32 channel bias and final-axis channel scales are supported when the
existing exact proof accepts every channel. Runtime qparams, other axes, pooling,
extra live outputs and broader model graphs remain explicit compatibility scope. These source
changes do not claim full parity or execution qualification.
Source matching of static f32/channel readout currently covers rank-two GEMM.
Batched bias or varying-channel target readout still refuses explicitly.

To compile authored canonical IR, identify that input explicitly:

```python
from merlin.api import Source, compile

source = Source(Path("region.interface.mlir").read_text(),
                kind="merlin.interface.v1")
result = compile(source, backend="gemmini", output=Path("out/build/interface"))
```

The normal route saves typed Gemmini IR, LLVM-dialect IR and provider records.
`--llvm-bin /absolute/path/to/llvm/bin` additionally selects native object
construction and its independent instruction audit. Execution and numerical
qualification remain separate from compilation.

## Review fusion and lowering

The public backend contracts are imported from
`merlin.compiler.backend.interface`. Canonical parsing lives in
`merlin.compiler.ir.interface_contract`. Backend authors use these without
importing the host compiler driver or evaluator; SDK30 declares their reviewed
dependency set and shared transformations remain in the selected Merlin base.

| Question | Open first |
| --- | --- |
| Which implementations are available? | `src/gemmini/capabilities.py`: raw and readout families |
| Which source chain is fused, and why? | Merlin `compiler/lower/interface_readout.py`: `match_readout()` |
| How is it lowered to Gemmini? | `src/gemmini/conversion/from_interface.py`: `admit_interface()` and `convert_interface()` |

Merlin discovers raw and fused source groups and checks their complete boundaries.
Its matcher preserves the original ordered scale bits, rounding, clamp and live
outputs in `interface.commit`'s typed readout record. Gemmini then checks whether
its existing store implements that exact arithmetic. A declared fusion capability
does not replace the numerical proof. Validation checks the region without
building a kernel; materialization happens in the compilation stage.

For example, a matmul followed by an admitted scaling/bias/rounding/clamp chain
can become one target region. `readout.v2` retains the actual scalar or channel
constants as `interface.commit.readout_params`, with ordered steps referencing
those SSA operands. The original f32 bias stays f32. Target admission proves an
equivalent i32 preload, if one exists; it never substitutes a rounded bias by
inspection. Varying store scales reuse the existing per-column strategy without
hidden scratch. A second live accumulator consumer prevents this linear fusion.
Dynamic parameters and a failed channel proof refuse with a reason.

The shared compile service saves `merlin.interface.mlir`. System compilation
also records candidate refusals and selected regions in its planning artifacts.
Within a provider preference, the baseline policy tries larger admitted regions
first and then stable identities; it makes no measured performance claim.

Optional native compilation adds `call.c` and `c_call_requirements`, binding the
actual object and input/output order. These are proposed call requirements.
When a bias preload is proved, the wrapper binds its exact i32 table as aligned
read-only storage. It remains derived target data, not another runtime argument;
the two program inputs and one output keep their original order. The table and
its byte count are checked against the target readout proof and ABI record.
Merlin's `SystemCompiler` or `PlannedCompiler` requires an original-caller
`validate_completion` callback before using the device wrapper for C dispatch.
That callback must check the selected platform's completion and CPU-visibility
contract against the actual products. A fence or object audit does not approve
the call, and no such hardware evidence was generated in this source-only work.

## Historical compatibility routes

Older source matchers and schedules remain available explicitly:

- `--pipeline direct` selects the preserved paper source/logical grammar route,
  including its existing mixed-source callbacks and numerical readout proofs.
- `--pipeline source` selects the source-function compatibility pass. It delegates
  source normalization to Merlin and then uses the canonical Interface converter.
- `--pipeline primitive` accepts explicit typed Gemmini commands with LLVM control
  flow. Start with `python examples/typed_matmul.py --output out/build/typed`.

For example:

```sh
gemmini-opt examples/matmul.mlir --pipeline direct --output out/build/legacy-direct
```

Python callers select the same route with
`CompileOptions(parameters={"gemmini.pipeline": "direct"})`.
`gemmini.compile_source()` now uses Merlin's normal preparation boundary;
`gemmini.compile_legacy_source()` names the old direct convenience service.
`compatibility.py` retains explicitly named legacy proposal hooks and recipes.
They do not participate in normal source discovery or reinterpret existing tickets
as Interface tickets.

For an existing selection produced through the historical source proposal
protocol, bind the explicit adapter at both discovery and compilation. Do not
combine its old patterns or recipes with the normal backend's Interface context.
Given that same checked `selection`, its compilation binding is:

```python
from gemmini.compatibility import legacy_source_backend
from merlin.api import CompileOptions, compile
from merlin.compiler.system import PlannedCompiler, RegionBackend

options = CompileOptions(parameters={"gemmini.pipeline": "direct"})
binding = RegionBackend(legacy_source_backend, entry="forward", options=options)
compiler = PlannedCompiler(selection, {"gemmini": binding})
result = compile(Path("model.mlir"), backend=compiler,
                 output=Path("out/build/legacy-planned"))
```

Use `legacy_source_backend` as the provider during that selection's discovery,
too. It exposes the original `describe`, `propose`, `propose_page` and selected
lowering contract; it refuses compilation unless `direct` is explicitly selected.
Existing target/numerical admission, topology checks and ticket identities still
apply. This adapter preserves the old dense/readout proposal domain; it does not
grant new source coverage or a synchronous device call ABI.

`conversion/from_source.py` remains the `gemmini-from-source` xDSL compatibility
pass. `conversion/to_llvm.py` exposes the real `GemminiToLLVMPass` for target
conversion. Native emission needs an explicit LLVM tool directory. A final linked
ELF needs a fresh instruction audit after its runtime is linked.

## Where the implementation lives

```text
src/gemmini/
  backend.py             # canonical input contract, implementation offers and lowering
  capabilities.py        # implemented Interface constraints and artifact pipelines
  api.py                 # public Merlin call and explicit direct compatibility service
  pipelines.py           # Interface conversion service and preserved source strategies
  compatibility.py       # historical linalg proposal hooks and selected recipes
  dialect.py             # semantic command operations and preserved typed forms
  semantic.py            # named command fields, dynamic operands and verification
  adapter.py             # target ABI and completion hooks
  patterns/              # historical source matching and target numerical legality
  machine/               # semantic commands, terminal encoding and target requirements
  frontend/              # preserved compatibility grammar and input records
  conversion/
    from_interface.py    # canonical Merlin Interface -> typed Gemmini IR
    readout.py           # exact static bias/scale admission and target proof records
    from_source.py       # explicit source-function compatibility pass
    source/              # preserved source adapters
    typed.py             # typed Gemmini input and artifact service
    to_llvm.py           # Gemmini operation conversion
    native.py            # optional native tool and artifact construction
  lower/                 # dense, convolution, products, movement and fused schedules
    primitive/           # preserved typed kernel-building implementations
  transforms/overrides/  # local customizations of shared scheduling contracts
  emit/                  # typed emission, callable products and instruction audits
  data/                  # selected target/profile declarations
examples/
tests/
```

Shared region boundaries and outlining live in
`merlin.compiler.partition.callback_regions`. Host compilation and LLVM
materialization live in `merlin.compiler.build.host_regions` and
`merlin.compiler.build.llvm_bundle`. Those owners do not import Gemmini.

`describe_compiler()` describes canonical input operations, implementation
constraints, target pipelines and artifacts. `propose_interface()` checks an
already prepared region and offers a target recipe. Merlin binds the offer to
source operations, ports, placement and independent admission. The OOT provider
does not search the original model for source fusion opportunities.

These boundary changes have received source-only review. No compiler runs, tests,
native builds or experiments have qualified them. Structural verification does
not prove arithmetic, dynamic ranges, physical completion or actual execution.

## Follow a shared transformation

To inspect shared transformations in the preserved paper schedule, select
`--pipeline direct` and open `lower/dense/base.py`:

1. `_schedule` constructs Merlin's `DenseProblem`, `DenseResources` and
   `DenseLoopStorage` from the admitted geometry and Gemmini storage mapping.
2. It calls `merlin.compiler.schedule.dense.compact.schedule_compact_dense`.
   Merlin constructs and checks the counted schedule. `_adapter` maps shared
   load/preload/compute/store operations to Gemmini instruction operands.
3. Retained and segmented routes use the same shared loop, operand-retention,
   transfer and completion analyses. The selected target route supplies its
   resource limits and additional legality checks.
4. `machine/commands.py` retains the unpacked command fields. `emit/context.py`
   builds named Gemmini operations with scalar control and address calculations.
5. The target module is verified and saved. `conversion/to_llvm.py` then lowers
   it using the terminal ISA packers, preserving source/task attributes.

Convolution follows the same pattern with Merlin's checked window-transfer and
counted-loop APIs. Many scheduling-library entries are Python rewrite functions,
not standalone native MLIR passes. A backend composes the applicable functions;
it does not automatically run every library transformation.

`examples/native.py` retains explicit kernel-builder options for inspecting
preserved implementations. The native artifact builder itself imports no
example kernel classes.

## Customize a pass without forking Merlin

All backends use the same selected Merlin base. Put a Gemmini-specific pass in
`transforms/`; put a local customization of a shared pass in
`transforms/overrides/`. The current store-epoch and segmented-frontier overrides
name their base contracts and retain the original verification and refusal rules.
Lowering selects them explicitly at the relevant stage. Import order does not
replace a shared Merlin function for another backend.

An override may compose the shared operation, supply an existing target hook, or
implement a named alternative with the same boundary contract. If the shared API
needs a reusable hook, add it once to the common Merlin base. Keep the changed pass
implementation in this repository rather than carrying another SDK checkout.

Future source publications use the host-selected layout policy: installed `src/`
entrypoints or native CMake sources, with generated builds/results and copied SDKs
excluded. Layout conformance is separate from numerical and hardware verification.

## Artifact and execution scope

`gemmini.pipeline=direct` retains explicit native-object emission through the
`gemmini.emit=native-object` tool/ISA options. It does not publish an admitted
synchronous C-call boundary: selected-platform accelerator completion and CPU
visibility still need independent evidence. `gemmini.emit=c-call` explicitly refuses.
The primitive pipeline also preserves its original stock hardware-profile restrictions.

These are region compilers. Platform image construction and hart selection belong
to Merlin's selected system builder. Native tool invocation, arithmetic correctness,
memory visibility and observed accelerator execution are separate claims.

## Reproduce the original work

The exact paper compiler, frozen SDKs and measured records remain on
[`mlsys-paper-v1/refinement/exo-kernels-4plus4h`](https://github.com/ucb-bar/gemmini-mlir/tree/mlsys-paper-v1/refinement/exo-kernels-4plus4h).
The later paper metadata, including the final experiment identity and manifest,
remain on [`paper/refinement/exo-kernels-4plus4h`](https://github.com/ucb-bar/gemmini-mlir/tree/paper/refinement/exo-kernels-4plus4h).
The handwritten source and its experiment/reproduction drivers remain at
[`9e30aa0`](https://github.com/ucb-bar/gemmini-mlir/tree/9e30aa0f15f6985539697c71d92294fde1846372).
Those references preserve their original inputs and evidence. The active package
keeps the reusable compiler implementations; it does not carry their SDK copies,
measured catalogs or run payloads.
