#!/usr/bin/env python3
"""Compare the same raw integer projection group under two compiler policies.

The geometry follows shared-input projection workloads. All member outputs and
the input remain distinct. This isolates device scheduling and does not include
host quantization, dequantization, model state, or whole-model execution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exact_interface_replay import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','host-package','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--rows',type=int,nargs='+',default=[1,32])
    parser.add_argument('--reduction',type=int,default=2048)
    parser.add_argument('--widths',type=int,nargs='+',default=[2048,256,256])
    parser.add_argument('--repetitions',type=int,default=4)
    args=parser.parse_args()
    if args.output.exists() or min(*args.rows,args.reduction,*args.widths)<=0 or len(args.widths)<2:
        raise ValueError('select fresh output and positive shared-input product geometry')
    if not 2<=args.repetitions<=8:
        raise ValueError('select 2..8 repetitions')
    args.output.mkdir(parents=True)
    from merlin.llvmlower.device_shim import logical_buffers
    from merlin.model_check.replay import ReplayCase
    from merlin.targetgen.contract.interface_emit import emit_interface_mlir

    interfaces,cases,compilers={},[],{}
    for rows in args.rows:
        rng=np.random.default_rng(1711+rows)
        lhs=rng.integers(-7,8,(rows,args.reduction),dtype=np.int8)
        weights=[rng.integers(-7,8,(args.reduction,n),dtype=np.int8) for n in args.widths]
        expected=tuple(lhs.astype(np.int32)@w.astype(np.int32) for w in weights)
        tensors=dict(A=dict(shape=list(lhs.shape),dtype='i8',role='input'))
        for i,w in enumerate(weights):tensors['W'+str(i)]=dict(shape=list(w.shape),dtype='i8',role='weight')
        for i,y in enumerate(expected):tensors['Y'+str(i)]=dict(shape=list(y.shape),dtype='i32',role='output')
        commands=[]
        for i in range(len(weights)):
            commands.extend([
                dict(opcode='RES_PACK',operands=dict(src='W'+str(i),dst='R'+str(i)),attributes=dict(layout='packed_rhs')),
                dict(opcode='MATMUL_RESIDENT',operands=dict(lhs='A',rhs='R'+str(i),dst='C'+str(i))),
                dict(opcode='COMMIT',operands=dict(src='C'+str(i),dst='Y'+str(i)),attributes=dict(output_dtype='i32',epilogue=[])),
                dict(opcode='EVICT',operands=dict(handle='R'+str(i)))])
        interface=emit_interface_mlir(dict(abi_version='0.1',target='gemmini',tensors=tensors,commands=commands))
        names=[]
        for name,compiler in [('baseline',args.baseline),('candidate',args.candidate)]:
            symbol=f'projection_{name}_m{rows}';names.append(symbol)
            interfaces[symbol]=interface;compilers[symbol]=compiler
        buffers,why=logical_buffers(interface)
        if why or buffers is None:raise ValueError(why)
        values=dict(A=lhs,**{'W'+str(i):w for i,w in enumerate(weights)},
                    **{'Y'+str(i):np.zeros_like(y) for i,y in enumerate(expected)})
        for repeat in range(args.repetitions):
            for index in ((0,1) if repeat%2==0 else (1,0)):
                cases.append(ReplayCase(names[index],f'rows={rows}/repeat={repeat}/'+('baseline' if index==0 else 'candidate'),
                                        tuple(b.role for b in buffers),tuple(values[b.name] for b in buffers),expected))
    report=run(interfaces,cases,compiler_by_symbol=compilers,host_package=args.host_package,output=args.output/'work')
    report.update(schema='gemmini.shared_projection_comparison.v1',rows=args.rows,reduction=args.reduction,
                  widths=args.widths,scope=__doc__,producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  replay_producer_sha256=hashlib.sha256(Path(__file__).with_name('exact_interface_replay.py').read_bytes()).hexdigest())
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],output=str(args.output))),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
