"""Build raw-i32 TinyLlama providers from shapes and explicit compiler inputs."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from append_provider import Elf, pin
from build_inputs import arguments
ARGS = arguments('tinyllama')
ROOT = Path(__file__).resolve().parent
OUT = ARGS.output
TMP = OUT / 'tmp'
TMP.mkdir()
COMPILER = ARGS.compiler
GENERIC = ARGS.generic_library
PYTHON = str(ARGS.candidate_python)
TOOLS = ARGS.llvm_bin
GCC = str(ARGS.riscv_gcc)
ENV = dict(os.environ, TMPDIR=str(TMP), PYTHONDONTWRITEBYTECODE='1',
           PYTHONPATH=os.pathsep.join(map(str, [COMPILER / 'compiler_library', GENERIC])))
commands = []


def run(argv, name, timeout=180, stdout=None):
    start = time.time_ns()
    r = subprocess.run(list(map(str, argv)), capture_output=True, timeout=timeout, env=ENV, cwd=OUT)
    (OUT / (name + '.stderr')).write_bytes(r.stderr)
    (stdout or OUT / (name + '.stdout')).write_bytes(r.stdout)
    commands.append(dict(argv=list(map(str, argv)), start_ns=start, end_ns=time.time_ns(), returncode=r.returncode))
    (OUT / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert r.returncode == 0, r.stderr.decode(errors='replace')[-4000:]
    return r


shapes = [(m, k, n) for m in (1, 128) for k, n in ((2048, 2048), (2048, 256), (2048, 5632), (5632, 2048))]
shapes += [(1, 2048, 32000), (128, 64, 128), (128, 128, 64), (1, 64, 144), (1, 144, 64), (1, 64, 160), (1, 160, 64)]
objects, catalog = [], []
for index, (m, k, n) in enumerate(shapes):
    name = f'm{m}k{k}n{n}'
    source = OUT / (name + '.mlir')
    source.write_text(f'''module attributes {{merlin_iface.version = "0.1", merlin_iface.target = "gemmini", merlin_iface.abi_version = "0.1"}} {{
  %W = merlin_iface.tensor {{name = "W", role = "weight"}} : tensor<{k}x{n}xi8>
  %A = merlin_iface.tensor {{name = "A", role = "input"}} : tensor<{m}x{k}xi8>
  %R = merlin_iface.resident_pack %W {{layout = "packed_rhs"}} : (tensor<{k}x{n}xi8>) -> !merlin_iface.resident
  %acc = merlin_iface.matmul %A, %R : (tensor<{m}x{k}xi8>, !merlin_iface.resident) -> !merlin_iface.acc<i32>
  %Y = merlin_iface.commit %acc {{name = "Y", epilogue = [], output_dtype = "i32"}} : (!merlin_iface.acc<i32>) -> tensor<{m}x{n}xi32>
  merlin_iface.evict %R : (!merlin_iface.resident) -> ()
}}
''')
    target, ll, obj = (OUT / (name + suffix) for suffix in ('.target.mlir', '.ll', '.o'))
    run([PYTHON, '-B', COMPILER / 'compiler.py', '--convert-iface-to-gemmini', '--emit-target-artifact', '--emit-command-buffer=' + str(OUT / (name + '.cb.json')), source], name + '-lower', stdout=target)
    # Only public entry symbol spelling changes, before the stock LLVM translation.
    text = target.read_text()
    assert 'kernel_entry' in text
    text = text.replace('kernel_entry', 'merlin_' + name).replace('kernel_complete', 'complete_' + name)
    target.write_text(text)
    run([TOOLS / 'mlir-translate', '--mlir-to-llvmir', target, '-o', ll], name + '-translate')
    run([TOOLS / 'clang-23', '--target=riscv64-unknown-elf', '-march=rv64imafdc', '-mabi=lp64d', '-mcmodel=medany', '-msmall-data-limit=0', '-mno-relax', '-O3', '-fno-vectorize', '-fno-slp-vectorize', '-ffunction-sections', '-fdata-sections', '-c', ll, '-o', obj], name + '-object')
    objects.append(obj)
    catalog.append(dict(shape=[m, k, n], source=pin(source), command_buffer=pin(OUT / (name + '.cb.json')), object=pin(obj), symbol='merlin_' + name, argument_order=['W', 'A', 'Y']))
    print(name, 'compiled', flush=True)

decl = '\n'.join('extern void ' + row['symbol'] + '(const void*,const void*,void*);' for row in catalog)
dispatch = '\n'.join(f'  if (m=={m} && k=={k} && n=={n}) {{ merlin_m{m}k{k}n{n}(b,a,c); return; }}' for m, k, n in shapes)
code = '''#include <stdint.h>
''' + decl + '''
__attribute__((noreturn,noinline)) static void fail(unsigned code) {
  __asm__ volatile("fence":::"memory");
  *(volatile uint64_t*)(uintptr_t)0x80001000ULL=((uint64_t)code<<1)|1;
  for (;;) __asm__ volatile("wfi");
}
static void dispatch(const int8_t*a,const int8_t*b,int32_t*c,int m,int k,int n,int sa,int sb,int sc,int trans) {
  if (!a || !b || !c || sa!=k || sb!=n || sc!=n || trans!=0) fail(181);
''' + dispatch + '''
  fail(182);
}
__attribute__((used,noinline,section(".text.provider_entry.dense")))
void provider_dense(const int8_t*a,const int8_t*b,int32_t*c,int m,int k,int n,int mode) {
  if (m!=1 || mode!=2) fail(183);
  dispatch(a,b,c,m,k,n,k,n,n,0);
}
__attribute__((used,noinline,section(".text.provider_entry.generic")))
void provider_generic(const int8_t*a,const int8_t*b,int32_t*c,int m,int k,int n,int sa,int sb,int sc,int trans) {
  dispatch(a,b,c,m,k,n,sa,sb,sc,trans);
}
'''
wrapper = OUT / 'provider.c'
wrapper.write_text(code)
run([GCC, '-march=rv64imafdc', '-mabi=lp64d', '-mcmodel=medany', '-msmall-data-limit=0', '-mno-relax', '-O3', '-fno-builtin', '-ffunction-sections', '-fdata-sections', '-c', wrapper, '-o', OUT / 'provider.o'], 'wrapper')
linker = OUT / 'provider.ld'
linker.write_text('''OUTPUT_ARCH(riscv)
ENTRY(provider_dense)
SECTIONS {
 . = 0x100000000;
 .text : { KEEP(*(.text.provider_entry*)) *(.text*) }
 . = ALIGN(4096);
 .rodata : { *(.rodata*) *(.srodata*) }
 .data : { *(.data*) *(.sdata*) }
 .bss : { *(.bss*) *(.sbss*) *(COMMON) }
 /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
''')
elf = OUT / 'provider.elf'
run([GCC, '-march=rv64imafdc', '-mabi=lp64d', '-mcmodel=medany', '-nostdlib', '-nostartfiles', '-Wl,--no-relax', '-Wl,--gc-sections', '-Wl,-Map=' + str(OUT / 'provider.map'), '-T', linker, OUT / 'provider.o', *objects, '-lgcc', '-o', elf], 'link')
e = Elf(elf)
symbols = e.symbols()
assert symbols['provider_dense']['address'] < 0x100000200
assert symbols['provider_generic']['address'] < 0x100000400
record = dict(status='compiled_not_executed', compiler=str(COMPILER), compiler_entry=pin(COMPILER / 'compiler.py'), source=pin(__file__), catalog=catalog, elf=pin(elf), symbols={key:symbols[key] for key in ('provider_dense', 'provider_generic')}, golden_or_model_data_supplied=False, selector='Exact supported runtime dimensions only. No expected outputs or tensor values.')
(OUT / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(status=record['status'], result=str(OUT / 'result.json'))))
