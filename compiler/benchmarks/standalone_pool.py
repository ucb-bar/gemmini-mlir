#!/usr/bin/env python3
"""Check scaled i8 pooling, including output-domain halos, on actual Spike.

The compiler receives only interfaces. Test values and independent expected
outputs enter the separate replay harness after compilation.
"""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np

from exact_interface_replay import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiler', 'host-package', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from merlin.llvmlower.device_shim import logical_buffers
    from merlin.model_check import kernel_reference
    from merlin.model_check.replay import ReplayCase
    from merlin.targetgen.contract.interface_emit import emit_interface_mlir

    interfaces, compilers, cases, entries, descriptions = {}, {}, [], {}, []
    for h, w, channels, padding in ((5, 7, 17, 1), (1, 1, 3, 4)):
        oh, ow = h + 2 * padding - 2, w + 2 * padding - 2
        for gain in (0.0, 0.5, 1.0, 2.0):
            symbol = f'pool_h{h}_w{w}_c{channels}_g{int(gain * 2)}'
            attrs = dict(pool_in_dims=[h, w], pool_size=[3, 3],
                         pool_stride=[1, 1], pool_padding=[padding] * 4,
                         pool_pad_value=-128, layout='nhwc', output_dtype='i8',
                         epilogue=['acc_scale', 'maxpool'], acc_scale=gain)
            cb = dict(abi_version='0.1', target='gemmini', tensors={
                'X': dict(shape=[h * w, channels], dtype='i8', role='input'),
                'Y': dict(shape=[oh * ow, channels], dtype='i8', role='output')},
                kernel_abi=dict(kind='whole_program', args=[
                    dict(tensor='X', access='read'), dict(tensor='Y', access='write')],
                    outputs=['Y']), commands=[dict(opcode='MAXPOOL2D',
                        operands=dict(src='X', dst='Y'), attributes=attrs)])
            interface = emit_interface_mlir(cb)
            buffers, why = logical_buffers(interface)
            if buffers is None or why or [b.name for b in buffers] != ['X', 'Y']:
                raise ValueError('unexpected standalone pooling ABI: ' + str(why))
            interfaces[symbol] = interface
            compilers[symbol] = args.compiler
            entries[symbol] = dict(name=symbol, op='maxpool2d', M=oh * ow, K=9, N=channels)
            count = h * w * channels
            patterns = [((np.arange(count) % 256) - 128).astype(np.int8),
                        (-1 - np.arange(count) % 127).astype(np.int8),
                        np.resize(np.array([-128, -127, -5, -3, -1, 1, 3, 5, 126, 127],
                                           dtype=np.int8), count)]
            for pattern, flat in enumerate(patterns):
                values = flat.reshape(1, h, w, channels)
                converted = np.clip(np.rint(values.astype(np.float32) * np.float32(gain)),
                                    -128, 127).astype(np.int8)
                padded = np.pad(converted, ((0, 0), (padding, padding),
                                           (padding, padding), (0, 0)),
                                constant_values=-128)
                expected = np.empty((1, oh, ow, channels), dtype=np.int8)
                for y in range(oh):
                    for x in range(ow):
                        expected[:, y, x, :] = padded[:, y:y + 3, x:x + 3, :].max(axis=(1, 2))
                values = values.reshape(h * w, channels)
                expected = expected.reshape(oh * ow, channels)
                reference = kernel_reference.evaluate(cb, {'X': values})['Y']
                if not np.array_equal(expected, reference):
                    raise ValueError('independent window calculation differs from command reference')
                for repeat in range(2):
                    cases.append(ReplayCase(symbol, f'{symbol}/pattern={pattern}/repeat={repeat}',
                        tuple(b.role for b in buffers), (values, np.zeros_like(expected)), (expected,)))
            descriptions.append(dict(symbol=symbol, input_shape=[1, h, w, channels],
                                     gain=gain, padding=padding, output_elements=prod(expected.shape)))
    report = run(interfaces, cases, compiler_by_symbol=compilers,
                 host_package=args.host_package, output=args.output, entries=entries)
    report.update(schema='gemmini.standalone_pool_replay.v1', cases=len(cases),
                  conditions=descriptions, producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Synthetic arithmetic checks, not model quality or physical performance')
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=report['passed'], cases=len(cases), output=str(args.output))), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
