#!/usr/bin/env python3
"""Spike exactness of strided-gather convolutions on random data.

Run once per retained compiler copy with ``POINTWISE_STRIDED_GATHER=on``;
``--provider`` names a directory of supplied interface files (optional) and
``--names`` selects them and/or the built-in synthetic shapes (``syn_*``).
The compiler receives only shape/ABI interfaces. Random operands and two
references (merlin kernel_reference command evaluation, and an independent
numpy strided-slice GEMM + f32 half-even scale + saturation) enter only the
replay; the two references must agree before Spike results are judged.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from exact_interface_replay import run


def synthetic():
    """Tail/stride/batch/seed variants of unpadded strided 1x1 sources."""
    from merlin.targetgen.contract.interface_emit import emit_interface_mlir
    rows = {}
    def conv(name, batch, h, w, ci, co, stride, *, bias=True, out='i8', relu=False, gain=0.0390625):
        oh, ow = (h - 1) // stride[0] + 1, (w - 1) // stride[1] + 1
        ep = (['bias_add'] if bias else []) + (['acc_scale'] if out == 'i8' else []) + (['relu'] if relu else [])
        attrs = dict(kernel=[1, 1, ci, co], stride=list(stride), padding=[0, 0, 0, 0], dilation=[1, 1],
                     epilogue=ep, output_dtype=out, layout='nhwc')
        if out == 'i8':
            attrs['acc_scale'] = gain
        if bias:
            attrs['bias'] = 'B'
        ts = {'W': dict(shape=[ci, co], dtype='i8', role='weight'),
              'A': dict(shape=[batch, h, w, ci], dtype='i8', role='input'),
              'Y': dict(shape=[batch * oh * ow, co], dtype=out, role='output')}
        if bias:
            ts['B'] = dict(shape=[co], dtype='i32', role='bias')
        cs = [dict(opcode='RES_PACK', operands=dict(src='W', dst='R'), attributes=dict(layout='packed_conv_rhs')),
              dict(opcode='CONV2D', operands=dict(ifm='A', weight='R', dst='Y'), attributes=attrs),
              dict(opcode='EVICT', operands=dict(handle='R'), attributes={})]
        rows[name] = emit_interface_mlir(dict(abi_version='0.1', target='gemmini', tensors=ts, commands=cs))
    conv('syn_b2_15x15_s2', 2, 15, 15, 48, 40, (2, 2), relu=True)      # batch>1, odd width, K/N tails
    conv('syn_9x10_s3x2', 1, 9, 10, 32, 24, (3, 2))                    # anisotropic stride
    conv('syn_6x16_s1x2', 1, 6, 16, 32, 32, (1, 2))                    # widened affine period
    conv('syn_7x7_s2_nobias_k8', 1, 7, 7, 8, 20, (2, 2), bias=False)   # zero-seed, short K
    conv('syn_14x14_s2_i32', 1, 14, 14, 64, 48, (2, 2), out='i32')     # full i32 readout
    return rows


def reference(cb, values):
    (command,) = [c for c in cb['commands'] if c['opcode'] == 'CONV2D']
    a = command['attributes']
    sh, sw = a['stride']
    x = values['A'][:, ::sh, ::sw, :].astype(np.int64)
    acc = x.reshape(-1, x.shape[-1]) @ values['W'].astype(np.int64)
    if 'bias' in a:
        acc = acc + values['B'].astype(np.int64)[None, :]
    acc = acc.astype(np.uint64).astype(np.uint32).astype(np.int32)  # i32 accumulator wrap
    if a['output_dtype'] == 'i32':
        return acc
    y = np.rint(acc.astype(np.float32) * np.float32(a['acc_scale']))
    if 'relu' in a['epilogue']:
        y = np.maximum(y, 0)
    return np.clip(y, -128, 127).astype(np.int8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiler', 'host-package', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--provider', type=Path, default=None,
                        help='directory holding supplied interface .mlir files (optional)')
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, default=2)
    args = parser.parse_args()
    from merlin.llvmlower.device_shim import logical_buffers
    from merlin.model_check import kernel_reference
    from merlin.model_check.replay import ReplayCase
    from merlin.targetgen.contract.interface_emit import parse_interface_mlir
    syn = synthetic()
    interfaces, compilers, cases, rows = {}, {}, [], []
    for name in args.names:
        interface = syn[name] if name in syn else (args.provider / (name + '.mlir')).read_text()
        symbol = 'gather_' + name
        buffers, why = logical_buffers(interface)
        if buffers is None or why:
            raise ValueError(name + ': ' + str(why))
        cb = parse_interface_mlir(interface)
        interfaces[symbol] = interface
        compilers[symbol] = args.compiler
        for seed in range(args.seeds):
            rng = np.random.default_rng(7919 * seed + sum(map(ord, name)))
            values = {}
            for b in buffers:
                if b.role.startswith('out'):
                    continue
                if b.dtype == 'i8':
                    values[b.name] = rng.integers(-128, 128, size=b.shape, dtype=np.int64).astype(np.int8)
                else:
                    values[b.name] = rng.integers(-(1 << 20), 1 << 20, size=b.shape, dtype=np.int64).astype(np.int32)
            [out] = [b for b in buffers if b.role.startswith('out')]
            ref = np.asarray(kernel_reference.evaluate(cb, values)[out.name]).reshape(out.shape)
            independent = reference(cb, values).reshape(out.shape)
            if not np.array_equal(ref.astype(np.int64), independent.astype(np.int64)):
                raise ValueError(name + ': independent numpy reference differs from command reference')
            expected = independent.astype({'i8': np.int8, 'i32': np.int32}[out.dtype])
            operands = tuple(values[b.name] if b.name in values else np.zeros_like(expected) for b in buffers)
            cases.append(ReplayCase(symbol, f'{symbol}/seed={seed}', tuple(b.role for b in buffers), operands, (expected,)))
        rows.append(dict(name=name, symbol=symbol, interface_sha256=hashlib.sha256(interface.encode()).hexdigest(),
                         buffers=[(b.name, b.role, list(b.shape), b.dtype) for b in buffers]))
    report = run(interfaces, cases, compiler_by_symbol=compilers, host_package=args.host_package, output=args.output)
    for row in report.get('emissions', []):
        low = row.get('lowering') or {}
        row['route'] = sorted(low)
        row['gather_verification'] = [g.get('verification') for g in low.get('pointwise_strided_gather', [])]
    report.update(schema='gemmini.strided_gather_replay.v1', cases=len(cases), interfaces=rows,
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Synthetic random-data exactness; Spike counters are not performance evidence')
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps(dict(passed=report['passed'], cases=len(cases), output=str(args.output),
                          routes={r['symbol']: r['route'] for r in report.get('emissions', [])})), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
