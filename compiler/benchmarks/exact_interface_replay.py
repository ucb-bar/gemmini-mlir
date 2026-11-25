"""Build literal interfaces, then check and time the same compiled objects.

Expected arrays enter only the separate post-build comparison harness. Candidate
entrypoints receive source interfaces without test operands or expected outputs.
"""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def timing_pass(judgments, plan):
    """One timed case may contain several independently checked outputs."""
    return bool(plan) and len(judgments) == len(plan) and all(
        row.get('symbol') == expected['symbol']
        and row.get('label') == expected['label']
        and row.get('exact') is True
        and row.get('cycles', 0) > 0
        and len(row.get('outputs', [])) == len(expected['outputs'])
        and all(output.get('exact') is True and output.get('reported') is True
                for output in row['outputs'])
        for row, expected in zip(judgments, plan, strict=True))


def run(interfaces, cases, *, compiler_by_symbol, host_package, output,
        entries=None, dram_base=0x80000000, dram_bytes=1 << 30):
    from merlin.llvmlower import toolchain
    from merlin.llvmlower.device_build import _objcopy, rename_object_command
    from merlin.model_check import diagnostics as DG, replay as RP
    from merlin.perf.isa_prohibition import scan_elf
    from merlin.targetgen import capsule_common as CC
    from merlin.targetgen.package_runtime import load_package

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tc = RP.toolchain_for(host_package)
    kernels, objects, emissions = {}, [], []
    def command(argv):
        done = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=180)
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
    for symbol, interface in interfaces.items():
        selected = output/(symbol+'.mlir')
        selected.write_text(interface)
        generated = output/symbol
        cb, _ = CC.lower_interface(load_package(str(compiler_by_symbol[symbol])),
                                   selected, generated, contract=None, timeout=180)
        actual = generated/'input.interface.mlir'
        if actual.read_text() != interface or selected.read_text() != interface:
            raise ValueError('actual compiler input differs from the selected interface')
        ll, raw, obj = (generated/name for name in ('kernel.ll', 'kernel.raw.o', 'kernel.o'))
        command([toolchain.mlir_translate(), '--mlir-to-llvmir', generated/'lowered.llvm.mlir', '-o', ll])
        command([toolchain.clang(), *tc.device_cflags, '-c', ll, '-o', raw])
        command(rename_object_command(_objcopy(), 'kernel_entry', symbol, raw, obj))
        kernels[symbol] = symbol
        objects.append(obj)
        emissions.append(dict(symbol=symbol, actual_interface_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                              compiler=str(compiler_by_symbol[symbol]),
                              lowering=cb.get('params', {}).get('compiler_lowering'),
                              object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest()))
    results = {}
    for kind, writer in [('timed', RP._write_image_sources), ('all_elements', DG.write_sources)]:
        image=output/kind; image.mkdir()
        main_c, data_s, plan = writer(image, cases, kernels, interfaces)
        (image/'plan.json').write_text(json.dumps(plan, indent=2,
            default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v))+'\n')
        elf=RP.link_image(image,main_c,data_s,objects,tc,defsyms={
            'MERLIN_DRAM_BASE':dram_base,'MERLIN_DRAM_SPAN':dram_bytes,
            'MERLIN_WEIGHTS_BASE':dram_base+(64<<20)})
        scan=scan_elf(elf,target='gemmini',roles=['loop_descriptor'])
        if scan.get('status')!='measured' or scan.get('clean') is not True:
            raise ValueError('final image did not pass the no-FSM instruction scan')
        argv,engine=RP.spike_argv('gemmini',elf,dram_base=dram_base,dram_bytes=dram_bytes)
        done=subprocess.run(argv,cwd=engine['cwd'],env=engine['environment'],capture_output=True,timeout=300)
        console=done.stdout.decode('latin-1')+done.stderr.decode('latin-1')
        (image/'console.txt').write_text(console)
        if done.returncode or 'MCDONE' not in console:
            raise ValueError('Spike did not complete the whole image')
        if kind=='timed':
            judgments=RP.judge_console(console,plan)
            passed=timing_pass(judgments, plan)
        else:
            summaries=[line.split() for line in console.splitlines() if line.startswith('MCDSUM ')]
            expected={(p['case'],i) for p in plan for i in range(len(p['outputs']))}
            if (len(summaries)!=len(expected) or {(int(s[1]),int(s[2])) for s in summaries}!=expected
                    or any(int(s[3])!=0 for s in summaries)):
                raise ValueError('missing, duplicate or nonzero element comparison')
            judgments=DG.parse_console(console,plan,entries or {})
            passed=len(judgments)==len(cases) and all(
                result.get('differing')==0 for row in judgments for result in row['results'])
            for row in judgments:
                for result in row['results']:
                    if result.get('differing')==0: result.pop('hint',None)
        results[kind]=dict(passed=passed,judgments=judgments,invocation=argv,no_fsm=scan,
                           elf=dict(path=str(elf),sha256=hashlib.sha256(elf.read_bytes()).hexdigest()))
    return dict(passed=all(r['passed'] for r in results.values()),emissions=emissions,replay=results,
                counter_kind='functional_spike_instruction_proxy',
                performance_selection_eligible=False,
                performance_selection_reason='Functional counters check completion only. Compare calibrated Spike estimated_cycles or matched FireSim cycles to choose a schedule.',
                numerical_check='all-element bitwise guest comparison plus separate full-output digests')
