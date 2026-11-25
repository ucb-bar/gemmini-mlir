#!/usr/bin/env python3
"""Check standalone movement, residual and bias lowering exactly on Spike.

The compiler receives only interfaces. Random test values and independently
computed scalar host references enter only the separate replay harness. In
place cases call a small C wrapper that first copies one input into the
output buffer and then invokes the compiled kernel with that output pointer
also passed as the aliased input (``Y == B``, ``Y == A`` or ``Y == src``).

Run once per compiler copy, e.g. with ``ELEMENTWISE_BATCHES=off`` and ``on``
(and ``ELEMENTWISE_ORDERING=tracked`` with ``on``).
Guest cycle counts are functional instruction proxies, never performance.
"""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import subprocess

import numpy as np

from exact_interface_replay import timing_pass


def _sat(x):
    return np.clip(x, -128, 127)


def _scaled(x, gain):
    return _sat(np.rint(np.asarray(x, np.float32) * np.float32(gain))).astype(np.int8)


def _interfaces(provider):
    """Supplied ResNet-shaped interfaces plus tail-exercising synthetic ones."""
    from merlin.targetgen.contract.interface_emit import emit_interface_mlir

    def tensor(shape, dtype='i8', role='input'):
        return dict(shape=list(shape), dtype=dtype, role=role)

    def cb(tensors, command):
        return emit_interface_mlir(dict(abi_version='0.1', target='gemmini', tensors=tensors,
                                        commands=[command]))
    rows = {}
    if provider is not None:
        for name in ('copy_100352', 'res_conv_46_scale', 'sum_100352_relu1'):
            rows[name] = (provider / (name + '.mlir')).read_text()
    odd = 256 * 65 + 37  # full epochs, a balanced partial epoch, a row tail and a column tail
    rows['sum_odd_relu0'] = cb({'A': tensor([odd]), 'B': tensor([odd]), 'Y': tensor([odd], role='output')},
        dict(opcode='RESIDUAL_ADD', operands=dict(lhs='A', rhs='B', dst='Y'),
             attributes=dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=[], output_dtype='i8')))
    rows['sum_odd_relu1'] = cb({'A': tensor([odd]), 'B': tensor([odd]), 'Y': tensor([odd], role='output')},
        dict(opcode='RESIDUAL_ADD', operands=dict(lhs='A', rhs='B', dst='Y'),
             attributes=dict(lhs_scale=1.0, rhs_scale=1.0, bound_lsb=0, epilogue=['relu'], output_dtype='i8')))
    rows['scale_odd'] = cb({'A': tensor([odd]), 'Y': tensor([odd], role='output')},
        dict(opcode='MOVEMENT', operands=dict(src='A', dst='Y'),
             attributes=dict(epilogue=['acc_scale'], acc_scale=0.3779296875, output_dtype='i8')))
    rows['copy_odd'] = cb({'A': tensor([odd]), 'Y': tensor([odd], role='output')},
        dict(opcode='MOVEMENT', operands=dict(src='A', dst='Y'), attributes=dict(epilogue=[], output_dtype='i8')))
    rows['readout_i32_odd'] = cb({'A': tensor([odd], 'i32'), 'Y': tensor([odd], role='output')},
        dict(opcode='MOVEMENT', operands=dict(src='A', dst='Y'),
             attributes=dict(epilogue=['acc_scale', 'relu'], acc_scale=0.0625, output_dtype='i8')))
    rows['copy_i32_odd'] = cb({'A': tensor([odd], 'i32'), 'Y': tensor([odd], 'i32', role='output')},
        dict(opcode='MOVEMENT', operands=dict(src='A', dst='Y'), attributes=dict(epilogue=[], output_dtype='i32')))
    rows['bias_200x100'] = cb({'A': tensor([200, 100], 'i32'), 'B': tensor([100], 'i32', role='bias'),
                               'Y': tensor([200, 100], 'i32', role='output')},
        dict(opcode='BIAS_ADD', operands=dict(src='A', bias='B', dst='Y'), attributes=dict(output_dtype='i32')))
    return rows


def _reference(cb, values):
    """Independent scalar semantics for the single command of ``cb``."""
    (command,) = cb['commands']
    op, attrs, operands = command['opcode'], command.get('attributes', {}), command['operands']
    if op == 'RESIDUAL_ADD':
        out = _sat(values[operands['lhs']].astype(np.int64) + values[operands['rhs']].astype(np.int64))
        return (np.maximum(out, 0) if 'relu' in attrs.get('epilogue', []) else out).astype(np.int8)
    if op == 'MOVEMENT':
        src = values[operands['src']]
        out_dtype = cb['tensors'][operands['dst']]['dtype']
        if out_dtype == 'i32':
            return src.astype(np.int32)
        gain = attrs.get('acc_scale', 1.0) if 'acc_scale' in attrs.get('epilogue', []) else 1.0
        out = _scaled(src, gain)
        return np.maximum(out, 0).astype(np.int8) if 'relu' in attrs.get('epilogue', []) else out
    if op == 'BIAS_ADD':
        src, bias = values[operands['src']], values[operands['bias']]
        return (src.astype(np.int64) + bias.astype(np.int64)[None, :]).astype(np.uint32).astype(np.int32)
    raise ValueError(op)


def _values(rng, spec):
    shape = tuple(spec['shape'])
    if spec['dtype'] == 'i8':
        flat = rng.integers(-128, 128, size=prod(shape), dtype=np.int64)
        flat[:6] = [-128, 127, -1, 0, 1, -127]
        return flat.astype(np.int8).reshape(shape)
    # Representable exactly in f32 so readout scaling has one rounding.
    flat = rng.integers(-(1 << 22), 1 << 22, size=prod(shape), dtype=np.int64)
    flat[:4] = [-(1 << 22), (1 << 22) - 1, 0, -1]
    if spec.get('role') == 'bias':
        flat[4:6] = [(1 << 31) - 1, -(1 << 31)]  # exercise i32 wrap
    return flat.astype(np.int32).reshape(shape)


WRAPPER = '''
extern void {kernel}({params});
void {wrapper}({params_named}) {{
  volatile signed char *dst = (volatile signed char *){out};
  const volatile signed char *src = (const volatile signed char *){copy};
  for (unsigned long i = 0; i < {nbytes}UL; ++i) dst[i] = src[i];
  __asm__ volatile("fence" ::: "memory");
  {kernel}({call});
}}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiler', 'host-package', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--provider', type=Path, default=None,
                        help='directory holding supplied interface .mlir files (optional)')
    parser.add_argument('--seed', type=int, default=20261118)
    args = parser.parse_args()
    from merlin.llvmlower import toolchain
    from merlin.llvmlower.device_build import _objcopy, rename_object_command
    from merlin.llvmlower.device_shim import logical_buffers
    from merlin.model_check import diagnostics as DG, kernel_reference, replay as RP
    from merlin.model_check.replay import ReplayCase
    from merlin.perf.isa_prohibition import scan_elf
    from merlin.targetgen import capsule_common as CC
    from merlin.targetgen.package_runtime import load_package
    from merlin.targetgen.contract.interface_emit import parse_interface_mlir

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    tc = RP.toolchain_for(args.host_package)
    rng = np.random.default_rng(args.seed)
    interfaces = _interfaces(args.provider)

    def command(argv):
        done = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=300)
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
    kernels, objects, emissions, cases, wrappers = {}, [], [], [], []
    case_interfaces = dict(interfaces)
    for symbol, interface in interfaces.items():
        selected = output / (symbol + '.mlir')
        selected.write_text(interface)
        generated = output / symbol
        cb, _ = CC.lower_interface(load_package(str(args.compiler)), selected, generated,
                                   contract=None, timeout=600)
        ll, raw, obj = (generated / name for name in ('kernel.ll', 'kernel.raw.o', 'kernel.o'))
        command([toolchain.mlir_translate(), '--mlir-to-llvmir', generated / 'lowered.llvm.mlir', '-o', ll])
        command([toolchain.clang(), *tc.device_cflags, '-c', ll, '-o', raw])
        command(rename_object_command(_objcopy(), 'kernel_entry', symbol, raw, obj))
        kernels[symbol] = symbol
        objects.append(obj)
        lowering = cb.get('params', {}).get('compiler_lowering') or {}
        batches = lowering.get('elementwise_batches') or []
        emissions.append(dict(symbol=symbol, object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
            consumed_schedule=[b.get('consumed_schedule', 'baseline') for b in batches] or ['baseline'],
            consumed_ordering=[b.get('consumed_ordering', 'drained') for b in batches if 'proof' in b],
            batch_epochs=[b['proof']['dynamic_batch_epochs'] for b in batches if 'proof' in b],
            completion_drains=[b['proof']['dynamic_completion_drains'] for b in batches if 'proof' in b]))
        buffers, why = logical_buffers(interface)
        if buffers is None or why:
            raise ValueError('unexpected logical ABI: ' + str(why))
        reference_cb = parse_interface_mlir(interface)
        specs = reference_cb['tensors']
        for repeat in range(2):
            values = {b.name: _values(rng, specs[b.name]) for b in buffers if b.kind != 'output'}
            expected = _reference(reference_cb, values)
            (name_out,) = [b.name for b in buffers if b.kind == 'output']
            (only,) = reference_cb['commands']
            # The fast command reference models plain movement and bias only
            # (its MOVEMENT ignores readout epilogues); cross-check where it applies.
            if only['opcode'] == 'BIAS_ADD' or (only['opcode'] == 'MOVEMENT'
                                                and not only.get('attributes', {}).get('epilogue')):
                reference = kernel_reference.evaluate(reference_cb, values)
                if not np.array_equal(np.asarray(reference[name_out]).astype(expected.dtype).reshape(expected.shape),
                                      expected):
                    raise ValueError(f'independent reference differs from command reference for {symbol}')
            roles = tuple(b.role for b in buffers)
            operands = tuple(values[b.name] if b.kind != 'output' else np.zeros_like(expected) for b in buffers)
            cases.append(ReplayCase(symbol, f'{symbol}/random={repeat}', roles, operands, (expected,)))
            # In place: the output buffer is also an identity input of the same extent and dtype.
            if repeat or reference_cb['commands'][0]['opcode'] == 'BIAS_ADD':
                continue
            out = next(b for b in buffers if b.kind == 'output')
            for alias in [b for b in buffers if b.kind != 'output']:
                if specs[alias.name]['dtype'] != specs[out.name]['dtype'] or specs[alias.name]['shape'] != specs[out.name]['shape']:
                    continue
                wrapper = f'inplace_{alias.name}_{symbol}'
                index = {b.name: i for i, b in enumerate(buffers)}
                names = [f'p{i}' for i in range(len(buffers))]
                call = [names[index[out.name]] if b.name == alias.name else names[i] for i, b in enumerate(buffers)]
                nbytes = prod(specs[out.name]['shape']) * (1 if specs[out.name]['dtype'] == 'i8' else 4)
                wrappers.append(WRAPPER.format(kernel=symbol, wrapper=wrapper,
                    params=', '.join('void *' for _ in buffers),
                    params_named=', '.join(f'void *{n}' for n in names),
                    out=names[index[out.name]], copy=names[index[alias.name]], nbytes=nbytes,
                    call=', '.join(call)))
                kernels[wrapper] = wrapper
                case_interfaces[wrapper] = interface
                cases.append(ReplayCase(wrapper, f'{symbol}/in_place_output_is_{alias.name}', roles, operands,
                                        (expected,)))
    source = output / 'inplace_wrappers.c'
    source.write_text('\n'.join(wrappers))
    command([tc.gcc, *tc.gcc_cflags, '-O2', '-c', source, '-o', output / 'inplace_wrappers.o'])
    objects.append(output / 'inplace_wrappers.o')
    results = {}
    for kind, writer in [('timed', RP._write_image_sources), ('all_elements', DG.write_sources)]:
        image = output / kind
        image.mkdir()
        main_c, data_s, plan = writer(image, cases, kernels, case_interfaces)
        (image / 'plan.json').write_text(json.dumps(plan, indent=2,
            default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)) + '\n')
        dram_base, dram_bytes = 0x80000000, 1 << 30
        elf = RP.link_image(image, main_c, data_s, objects, tc, defsyms={
            'MERLIN_DRAM_BASE': dram_base, 'MERLIN_DRAM_SPAN': dram_bytes,
            'MERLIN_WEIGHTS_BASE': dram_base + (64 << 20)})
        scan = scan_elf(elf, target='gemmini', roles=['loop_descriptor'])
        if scan.get('status') != 'measured' or scan.get('clean') is not True:
            raise ValueError('final image did not pass the no-FSM instruction scan')
        argv, engine = RP.spike_argv('gemmini', elf, dram_base=dram_base, dram_bytes=dram_bytes)
        done = subprocess.run(argv, cwd=engine['cwd'], env=engine['environment'], capture_output=True, timeout=1800)
        console = done.stdout.decode('latin-1') + done.stderr.decode('latin-1')
        (image / 'console.txt').write_text(console)
        if done.returncode or 'MCDONE' not in console:
            raise ValueError('Spike did not complete the whole image')
        if kind == 'timed':
            judgments = RP.judge_console(console, plan)
            passed = timing_pass(judgments, plan)
        else:
            summaries = [line.split() for line in console.splitlines() if line.startswith('MCDSUM ')]
            expected = {(p['case'], i) for p in plan for i in range(len(p['outputs']))}
            if (len(summaries) != len(expected) or {(int(s[1]), int(s[2])) for s in summaries} != expected
                    or any(int(s[3]) != 0 for s in summaries)):
                raise ValueError('missing, duplicate or nonzero element comparison')
            judgments = DG.parse_console(console, plan, {})
            passed = len(judgments) == len(cases) and all(
                result.get('differing') == 0 for row in judgments for result in row['results'])
        results[kind] = dict(passed=passed, judgments=judgments, invocation=argv, no_fsm=scan,
                             elf=dict(path=str(elf), sha256=hashlib.sha256(elf.read_bytes()).hexdigest()))
    report = dict(schema='gemmini.elementwise_batches_replay.v1',
                  passed=all(r['passed'] for r in results.values()), cases=len(cases),
                  labels=[c.label for c in cases], emissions=emissions, replay=results,
                  counter_kind='functional_spike_instruction_proxy', performance_selection_eligible=False,
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Synthetic random arithmetic checks, including same-base in-place aliasing; '
                        'not model quality or physical performance')
    (output / 'result.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps(dict(passed=report['passed'], cases=len(cases), output=str(output))), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
