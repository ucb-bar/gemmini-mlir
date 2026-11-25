# Reproduce complete-model kernel-provider comparisons

The tools here compile only declared shapes, numerical attributes and ABI metadata. They never supply expected tensors to the compiler. Original controller ELFs remain read-only. `bind_controller.py` creates a new ELF whose accelerator entrypoints call the generated provider, while preserving the controller, parameters, checks and cycle boundaries.

## Inputs

Use a checkout of this branch, Python 3.12 with the archived compiler dependencies, LLVM 23 at `a47bddccec30255619bb8c37fa59700e661d4e66`, and a RISC-V GCC/binutils toolchain with RV64IMAFDC and LP64D support. `dependencies/generic-library` is included in this repository. The measured compiler's Python dependencies include xDSL and Z3. Preserve exact interpreter/package and binary identities in each new build record.

Set `BACKEND` to this repository, `PYTHON` to the compiler interpreter, `LLVM_BIN` to the LLVM tools directory, `RISCV_GCC` to the RISC-V GCC executable, and `RUN` to a fresh output parent. Every output below must be outside the repository and frozen inputs.

```sh
python "$BACKEND/compiler/benchmarks/full_models/prepare_profile.py" combined-v3 --output "$RUN/compiler"
"$PYTHON" "$BACKEND/compiler/benchmarks/full_models/build_resnet.py" prepare --compiler "$RUN/compiler" --generic-library "$BACKEND/dependencies/generic-library" --candidate-python "$PYTHON" --llvm-bin "$LLVM_BIN" --riscv-gcc "$RISCV_GCC" --contract "$BACKEND/experiment/full-model-optimization/resnet-contract.json" --output "$RUN/provider"
"$PYTHON" "$BACKEND/compiler/benchmarks/full_models/build_resnet.py" build --compiler "$RUN/compiler" --generic-library "$BACKEND/dependencies/generic-library" --candidate-python "$PYTHON" --llvm-bin "$LLVM_BIN" --riscv-gcc "$RISCV_GCC" --contract "$BACKEND/experiment/full-model-optimization/resnet-contract.json" --output "$RUN/provider"
python "$BACKEND/compiler/benchmarks/full_models/bind_controller.py" --contract "$BACKEND/experiment/full-model-optimization/resnet-append.json" --original "$ORIGINAL_ELF" --provider "$RUN/provider/provider.elf" --output "$RUN/model.elf"
```

For TinyLlama, export `full-v1` instead and run `build_tiny.py` with the same compiler, library, interpreter, toolchain and output arguments. It needs no contract argument or prepare/build phase. Bind with `tiny-append.json`.

Profile export verifies every file against the measured inventory. It does not edit the checkout or imply that a different toolchain produces identical object bytes. Build records retain actual tool invocations and output hashes. Fresh builds require fresh numerical qualification.

## Original controller assets

Obtain the original model controllers from their owner. They contain model weights and evaluator data and are not redistributed here. The ResNet ELF must have SHA256 `5d01bb246765ce2a10b10aae7e8ad1e954e239c75e9ac2cf724eda9778f749e6`. TinyLlama must have SHA256 `f7a70f3a9ad2791956a808ae5aa212043614307e8ed5d5ab22328af41534de65`. Binding refuses a different input, overlapping memory, changed function prefixes or an existing output. The generated provider receives tensor pointers only at execution, not compilation.

## Numerical and hardware checks

Run the new ELF with the selected Gemmini Spike runtime using its recorded ISA, extension, privilege and 16-GiB memory map. For the retained target the memory argument is `-m0x80000000:0x400000000`. Bind the exact simulator binary and extension, not just a command found on PATH. Functional guest cycle counts are instruction proxies, not performance estimates.

On the equipped machine, submit with `fpga-run-elf "$RUN/model.elf"`. The guarded wrapper owns launch and teardown. Never run concurrent FPGA jobs or operate the manager directly. On another installation use its corresponding FireSim launch procedure and retain the hardware identity. Check the complete UART with:

```sh
python "$BACKEND/compiler/benchmarks/full_models/check_console.py" resnet50 "$UARTLOG"
```

Use `tinyllama` for the second model. The reader requires all 1,000 ResNet logits or all 1,056,032 TinyLlama comparison words with 33 step records. For a full result also verify exit status, actual uploaded ELF SHA256, the program selected by each simulator slot, and hardware configuration. The reader alone establishes none of those facts.

ResNet uses `FM full model cycles`, including flush, controller work, argmax and final conversion. Its printed `Total cycles` is a category sum. TinyLlama uses `compute_cycles`, including prefill, greedy token selection and cached decode. Both exclude output checking and printing. Do not compare these workloads with the separate Merlin 32-token, fixed-continuation study.

The retained records identify AGFI `agfi-09268e63eac5f1c08`. Source-to-bitstream closure remains separately unverified. The historical launcher's requested maximum-cycle parameter was not forwarded into the simulator command, which is recorded in the measurement provenance. No new hardware experiment was performed during release preparation.

## Results and external controls

See `experiment/full-model-optimization/measurements/full-models.json` for immutable measurement and raw-log hashes. Expert and stock automatic FSM controls remain separate implementations. The compiler does not use FSM loop instructions. Do not infer that isolated held-out kernel results are full-model quality results. Qwen and ViT quality failures and inaccessible Gemma weights are not promoted to successful complete-model evaluations.

To rebuild the separate stock automatic FSM provider, run `build_stock.py resnet` (or `tiny`) with `--riscv-gcc`, `--headers` pointing to the measured Gemmini software root, and a fresh `--output`. The script verifies the principal stock header hash. Bind its `provider.elf` using the same model append contract. Retain and check all included header dependencies as well as the principal hash. The fixed ResNet error stubs target only the exact original controller admitted by that contract. These control providers use hardware loops intentionally and must not be linked into the Merlin arm. Rebuilt controls require fresh numerical checks before timing.
