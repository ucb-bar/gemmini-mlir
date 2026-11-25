"""Build separate stock automatic FSM controls using operator-supplied headers."""
import argparse,json,subprocess
from pathlib import Path
from append_provider import pin
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('model',choices=['resnet','tiny'])
p.add_argument('--riscv-gcc',type=Path,required=True)
p.add_argument('--headers',type=Path,required=True,help='gemmini-rocc-tests root including include/ and rocc-software/')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args(); source=Path(__file__).resolve().parent/'stock';out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
header=a.headers.resolve()/'include/gemmini.h'
expected_headers=json.loads((source/'headers.json').read_text())
for relative, digest in expected_headers.items():
    if pin(a.headers.resolve()/relative)['sha256'] != digest:
        raise ValueError('header differs from measured input: '+relative)
flags=['-march=rv64imafdc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax','-O3','-fno-math-errno','-fno-builtin-printf','-fno-tree-vectorize','-ffunction-sections','-fdata-sections']
commands=[]
def run(argv):
    result=subprocess.run(list(map(str,argv)),capture_output=True)
    commands.append(dict(argv=list(map(str,argv)),returncode=result.returncode,stderr=result.stderr.decode(errors='replace')))
    (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    result.check_returncode()
objects=[out/'provider.o']
run([a.riscv_gcc,*flags,'-I'+str(a.headers.resolve()),'-I'+str(a.headers.resolve()/'rocc-software/src'),'-c',source/(a.model+'.c'),'-o',objects[0]])
if a.model=='resnet':
    objects.append(out/'stubs.o')
    run([a.riscv_gcc,*flags,'-c',source/'resnet_stubs.S','-o',objects[-1]])
run([a.riscv_gcc,*flags,'-nostdlib','-nostartfiles','-Wl,--no-relax','-T',source/(a.model+'.ld'),*objects,'-lgcc','-o',out/'provider.elf'])
(out/'result.json').write_text(json.dumps(dict(status='built_not_executed',provider=pin(out/'provider.elf'),header=pin(header),source=pin(source/(a.model+'.c'))),indent=2)+'\n')
