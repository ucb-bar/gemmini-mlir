# Full-model accelerator backend optimization

This development branch contains the numerical fixes and general scheduling improvements evaluated after the paper's Exo-assisted compiler. It preserves the existing compiler defaults. Select a measured configuration explicitly using the [reproduction guide](compiler/benchmarks/full_models/README.md).

| Configuration | Measured workload | Complete-model FireSim cycles |
| --- | --- | ---: |
| combined-v3 | ResNet-50, original common controller | 42,161,644 |
| full-v1 | TinyLlama, 128-token prefill and 32 greedy decode steps | 25,565,477,501 |

These are kernel-provider comparisons with the same original host controller and numerical program per model. They are separate from experiments that compile the full host program through Merlin. Each configuration has its own source inventory and results. The combined-v3 ResNet result does not establish a TinyLlama result for that configuration.

The original paper compiler remains on `paper/refinement/exo-kernels-4plus4h`. Existing records directly under `experiment/` describe that historical compiler, not the modified compiler on this branch. New measurements and exact configuration inventories are under [experiment/full-model-optimization](experiment/full-model-optimization). Historical documents retained inside exported compiler snapshots are provenance records, not current release instructions.

No weights, reference tensors, private controllers, or large execution artifacts are included in this repository. The guide identifies required external inputs and their expected hashes. Functional Spike checks establish numerical behavior. Performance numbers above come from FireSim, not retired-instruction counts.
