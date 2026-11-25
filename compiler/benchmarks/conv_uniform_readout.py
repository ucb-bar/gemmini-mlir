#!/usr/bin/env python3
"""Compare exact source convolution readouts with and without raw output reloads.

Inputs are signed-byte synthetic values generated independently of the compiler.
The source interface fixes every arithmetic attribute. Only the explicit readout
selection changes. Replay checks both result digests and records functional
Spike instruction proxies, which are not hardware cycle measurements.
"""

import argparse
import copy
import hashlib
import json
from math import prod
from pathlib import Path
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiler', 'host-package', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--interface', type=Path, action='append', required=True)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1731)
    parser.add_argument('--dram-base', type=lambda v: int(v, 0), default=0x80000000)
    parser.add_argument('--dram-bytes', type=int, default=1 << 30)
    args = parser.parse_args()
    if args.output.exists() or not 2 <= args.repetitions <= 8:
        raise ValueError('select fresh output and 2..8 repetitions')
    args.output.mkdir(parents=True)

    from merlin.llvmlower.device_shim import logical_buffers
    from merlin.model_check import kernel_reference
    from merlin.model_check import diagnostics as DG, replay as RP
    from merlin.model_check.replay import ReplayCase
    from merlin.targetgen import capsule_common as CC
    from merlin.targetgen.package_runtime import load_package
    from merlin.llvmlower import toolchain
    from merlin.llvmlower.device_build import _objcopy, rename_object_command
    from merlin.perf.isa_prohibition import scan_elf
    from merlin.targetgen.contract.interface_emit import emit_interface_mlir, parse_interface_mlir

    sidecar = {name: {} for name in ('signatures', 'entries', 'dtypes', 'call_buffers', 'programs')}
    sidecar['routed'] = []
    interfaces, cases, sources = {}, [], []
    for source_index, path in enumerate(args.interface):
        source = path.read_bytes()
        cb = parse_interface_mlir(source.decode())
        convs = [c for c in cb['commands'] if c['opcode'] == 'CONV2D']
        if len(convs) != 1 or any(c['opcode'] not in ('CONV2D', 'RES_PACK', 'EVICT') for c in cb['commands']):
            raise ValueError('each interface must contain one original convolution')
        command = convs[0]
        attrs = command['attributes']
        ci, co = attrs['kernel'][2:]
        dst = command['operands']['dst']
        if attrs.get('output_dtype') != 'i8' or cb['tensors'][dst]['dtype'] != 'i8':
            raise ValueError('this comparison requires an original i8 convolution output')
        rng = np.random.default_rng(args.seed + source_index)
        inputs = {name: rng.integers(-31, 32, spec['shape'], dtype=np.int8)
                  if spec['dtype'] == 'i8' else rng.integers(-4096, 4097, spec['shape'], dtype=np.int32)
                  for name, spec in cb['tensors'].items() if spec.get('role') in ('input', 'weight', 'bias')}
        outputs = kernel_reference.evaluate(cb, inputs)
        if set(outputs) != {dst}:
            raise ValueError('comparison needs the original single convolution result')
        expected = np.asarray(outputs[dst], dtype=np.int8)
        symbols = []
        for mode in ('off', 'direct'):
            selected = copy.deepcopy(cb)
            next(c for c in selected['commands'] if c['opcode'] == 'CONV2D')['attributes']['conv_uniform_column_panels'] = mode
            interface = emit_interface_mlir(selected)
            symbol = f'conv_{source_index}_{mode}'
            symbols.append(symbol)
            buffers, why = logical_buffers(interface)
            if buffers is None or why:
                raise ValueError(why)
            m = prod(cb['tensors'][dst]['shape']) // co
            shape = next(spec['shape'] for name, spec in cb['tensors'].items()
                         if name == command['operands']['ifm'])
            entry = dict(name=symbol, op='conv2d', M=m, K=prod(attrs['kernel'][:3]), N=co,
                         Himg=shape[1], Wimg=shape[2], ci=ci, kh=attrs['kernel'][0], kw=attrs['kernel'][1],
                         stride=attrs.get('stride', [1, 1]), padding=attrs.get('padding', [0]*4),
                         epilogue=attrs['epilogue'])
            sidecar['signatures'][symbol] = [m, prod(attrs['kernel'][:3]), co]
            sidecar['entries'][symbol] = entry
            sidecar['dtypes'][symbol] = ['i8', 'i8', 'i8']
            sidecar['call_buffers'][symbol] = [dict(role=b.role, shape=list(b.shape), dtype=b.dtype) for b in buffers]
            sidecar['programs'][symbol] = dict(entry=entry)
            interfaces[symbol] = interface
            (args.output / (symbol + '.mlir')).write_text(interface)
            # Operand names come from the checked interface ABI, not tensor
            # declaration order. The destination placeholder is overwritten.
            values = []
            from merlin.compile.logical_abi import logical_abi, kernel_arg_order
            abi = logical_abi(args.compiler / 'backend/data/abi.yaml')
            order = kernel_arg_order(selected, abi)
            if list(order) != [buffer.name for buffer in buffers]:
                raise ValueError('source and logical ABI pointer order disagree')
            for name in order:
                values.append(np.zeros_like(expected) if name == dst else inputs[name])
            for repeat in range(args.repetitions):
                cases.append(ReplayCase(symbol, f'source={source_index}/{mode}/repeat={repeat}',
                                        tuple(b.role for b in buffers), tuple(values), (expected,)))
        sources.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(source).hexdigest(),
                            symbols=symbols, output_elements=int(expected.size)))
    (args.output / 'sidecar.json').write_text(json.dumps(sidecar, indent=2) + '\n')
    work = args.output / 'work'
    work.mkdir()
    tc = RP.toolchain_for(args.host_package)
    package = load_package(str(args.compiler))
    kernels, objects, emissions = {}, [], []
    def command(argv):
        done = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=180)
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
    for symbol, interface in interfaces.items():
        selected = args.output / (symbol + '.mlir')
        generated = work / symbol
        cb, artifact = CC.lower_interface(package, selected, generated, contract=None, timeout=180)
        actual = generated / 'input.interface.mlir'
        if actual.read_text() != interface or selected.read_text() != interface:
            raise ValueError('actual compiler input differs from the selected interface')
        requested = next(c['attributes'] for c in parse_interface_mlir(interface)['commands'] if c['opcode'] == 'CONV2D')
        emitted = next(c['attributes'] for c in cb['commands'] if c['opcode'] == 'CONV2D')
        if any(emitted.get(key) != value for key, value in requested.items()):
            raise ValueError('compiler lost an original arithmetic or selection attribute')
        ll, raw, obj = (generated / name for name in ('kernel.ll', 'kernel.raw.o', 'kernel.o'))
        command([toolchain.mlir_translate(), '--mlir-to-llvmir', generated/'lowered.llvm.mlir', '-o', ll])
        command([toolchain.clang(), *tc.device_cflags, '-c', ll, '-o', raw])
        command(rename_object_command(_objcopy(), 'kernel_entry', symbol, raw, obj))
        kernels[symbol] = symbol
        objects.append(obj)
        emissions.append(dict(symbol=symbol, actual_interface_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                              lowering=cb.get('params', {}).get('compiler_lowering'),
                              object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest()))
    results = {}
    for kind, writer in [('timed', RP._write_image_sources), ('all_elements', DG.write_sources)]:
        image = work/kind; image.mkdir()
        main_c, data_s, plan = writer(image, cases, kernels, interfaces)
        (image/'plan.json').write_text(json.dumps(plan, indent=2,
            default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value))+'\n')
        elf = RP.link_image(image, main_c, data_s, objects, tc, defsyms={
            'MERLIN_DRAM_BASE': args.dram_base, 'MERLIN_DRAM_SPAN': args.dram_bytes,
            'MERLIN_WEIGHTS_BASE': args.dram_base + (64 << 20)})
        scan = scan_elf(elf, target='gemmini', roles=['loop_descriptor'])
        if scan.get('status') != 'measured' or scan.get('clean') is not True:
            raise ValueError('final image did not pass the no-FSM instruction scan')
        argv, engine = RP.spike_argv('gemmini', elf, dram_base=args.dram_base, dram_bytes=args.dram_bytes)
        done = subprocess.run(argv, cwd=engine['cwd'], env=engine['environment'], capture_output=True, timeout=180)
        console = done.stdout.decode('latin-1') + done.stderr.decode('latin-1')
        (image/'console.txt').write_text(console)
        if done.returncode or 'MCDONE' not in console:
            raise ValueError('Spike did not complete the whole image')
        if kind == 'timed':
            judged = RP.judge_console(console, plan)
            passed = len(judged) == len(cases) and all(j['exact'] and j.get('cycles', 0) > 0 for j in judged)
        else:
            summaries = [line.split() for line in console.splitlines() if line.startswith('MCDSUM ')]
            if (len(summaries) != len(cases) or len({tuple(s[1:3]) for s in summaries}) != len(cases)
                    or any(int(s[3]) != 0 for s in summaries)):
                raise ValueError('missing, duplicate or nonzero element comparison')
            judged = DG.parse_console(console, plan, sidecar['entries'])
            passed = len(judged) == len(cases) and all(
                output.get('differing') == 0 for row in judged for output in row['results'])
            for row in judged:
                for output in row['results']:
                    if output.get('differing') == 0:
                        output.pop('hint', None)  # This run deliberately checks every passing case.
        results[kind] = dict(passed=passed, judgments=judged, invocation=argv, no_fsm=scan,
                             elf=dict(path=str(elf), sha256=hashlib.sha256(elf.read_bytes()).hexdigest()))
    passed = all(r['passed'] for r in results.values())
    record = dict(schema='gemmini.uniform_conv_readout.v1', sources=sources, replay=results, emissions=emissions, passed=passed,
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  counter_kind='functional_spike_instruction_proxy',
                  performance_selection_eligible=False,
                  performance_selection_reason='Functional counters check completion only. Compare calibrated Spike estimated_cycles or matched FireSim cycles to choose a schedule.',
                  numerical_check='all-element bitwise guest comparison plus separate full-output digests',
                  scope='isolated synthetic-operand convolution calls, not model quality or model latency')
    (args.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(passed=passed, output=str(args.output))), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
