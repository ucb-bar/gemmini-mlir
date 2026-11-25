"""Build ResNet providers from declared shapes, gains and ABI metadata only."""
import concurrent.futures, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
from build_inputs import arguments
ARGS=arguments('resnet50')
D=ARGS.output
BASE=Path(__file__).resolve().parent
COMPILER=ARGS.compiler
GENERIC=ARGS.generic_library
PYTHON=ARGS.candidate_python
TOOLS=ARGS.llvm_bin
GCC=ARGS.riscv_gcc
TMP=D/'tmp';TMP.mkdir(exist_ok=True)
ENV=dict(os.environ,TMPDIR=str(TMP),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,[COMPILER/'compiler_library',GENERIC])),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def pin(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def run(argv,name,timeout=240,stdout=None):
 start=time.time_ns()
 r=subprocess.run(list(map(str,argv)),cwd=D,env=ENV,capture_output=True,timeout=timeout)
 (D/(name+'.stderr')).write_bytes(r.stderr);(stdout or D/(name+'.stdout')).write_bytes(r.stdout)
 (D/(name+'.command.json')).write_text(json.dumps(dict(argv=list(map(str,argv)),start_ns=start,end_ns=time.time_ns(),returncode=r.returncode),indent=2)+'\n')
 if r.returncode:raise RuntimeError(name+': '+r.stderr.decode(errors='replace')[-4000:])
 return r

def tensor(shape,dtype='i8',role='input'):return dict(shape=shape,dtype=dtype,role=role)
def command(op,operands,attrs=None):return dict(opcode=op,operands=operands,attributes=attrs or {})
def cb(tensors,commands):return dict(abi_version='0.1',target='gemmini',tensors=tensors,commands=commands)
def fbits(scale):return int.from_bytes(bytes.fromhex(scale['bits_le']),'little')

def prepare():
 # Use the same canonical interface emitter shipped in the frozen compiler.
 sys.path[:0]=list(map(str,[COMPILER/'compiler_library',GENERIC]))
 from merlin.targetgen.contract.interface_emit import emit_interface_mlir
 contract=json.loads(ARGS.contract.read_text())
 kernels={};wrappers=[]
 def add(name,buffer,kind):
  source=D/(name+'.mlir');source.write_text(emit_interface_mlir(buffer))
  row=dict(name=name,kind=kind,source=pin(source),logical_buffer=buffer,symbol='merlin_'+name)
  if name in kernels:assert kernels[name]==row
  kernels[name]=row
  return row['symbol']
 for entry in contract['entries']:
  variants=[]
  for use in entry['uses']:
   n=use['node'];op=n['op'];s=n.get('acc_scale',n.get('input_a_scale'));gain=s['value'];bits=fbits(s)
   relu=bool(n.get('activation_relu',False));name=n['name']
   if op=='conv2d':
    kh,kw,ci,co=n['kernel'];ish=n['input_shape'];osh=n['output_shape'];ep=['bias_add','acc_scale']+(['relu']if relu else[])
    attrs=dict(kernel=n['kernel'],stride=n['stride'],padding=n['padding'],dilation=[1,1],epilogue=ep,output_dtype='i8',acc_scale=gain,bias='B',layout='nhwc')
    if 'maxpool_after_i8_readout'in n:
     pool=n['maxpool_after_i8_readout'];attrs.update(pool_in_dims=n['convolution_output_shape'][1:3],pool_size=pool['kernel'],pool_stride=pool['stride'],pool_padding=pool['padding'],pool_pad_value=pool['padding_value']);ep.append('maxpool')
    ts={'W':tensor([kh*kw*ci,co],role='weight'),'A':tensor(ish),'B':tensor([co],'i32',role='bias'),'Y':tensor([math.prod(osh[:-1]),co],role='output')}
    cs=[command('RES_PACK',dict(src='W',dst='R'),dict(layout='packed_conv_rhs')),command('CONV2D',dict(ifm='A',weight='R',dst='Y'),attrs),command('EVICT',dict(handle='R'))]
    symbol=add(name,cb(ts,cs),'conv2d');call=f'{symbol}(w,a,b,c);'
   elif op=='matmul':
    m,k=n['input_shape'];_,nn=n['output_shape'];ep=['bias_add','acc_scale']+(['relu']if relu else[])
    ts={'W':tensor([k,nn],role='weight'),'A':tensor([m,k]),'B':tensor([nn],'i32',role='bias'),'Y':tensor([m,nn],role='output')}
    cs=[command('RES_PACK',dict(src='W',dst='R'),dict(layout='packed_rhs')),command('MATMUL',dict(lhs='A',rhs='R',dst='acc')),command('COMMIT',dict(src='acc',dst='Y'),dict(epilogue=ep,output_dtype='i8',acc_scale=gain,bias='B')),command('EVICT',dict(handle='R'))]
    symbol=add(name,cb(ts,cs),'matmul');call=f'{symbol}(w,a,b,c);'
   elif op=='global_average_pool':
    # Public all-ones reduction coefficients are shape-derived, not model values.
    ts={'W':tensor([49,2048],role='weight'),'A':tensor([1,49]),'Y':tensor([1,2048],role='output')}
    cs=[command('RES_PACK',dict(src='W',dst='R'),dict(layout='packed_rhs')),command('MATMUL',dict(lhs='A',rhs='R',dst='acc')),command('COMMIT',dict(src='acc',dst='Y'),dict(epilogue=['acc_scale'],output_dtype='i8',acc_scale=gain)),command('EVICT',dict(handle='R'))]
    symbol=add(name,cb(ts,cs),'global_average_pool');call=f'{symbol}(a,ones49,c);'
   elif op=='scaled_residual_add':
    count=math.prod(n['input_shape']);shape=[count//16,16]
    sym=add(name+'_scale',cb({'A':tensor(shape),'Y':tensor(shape,role='output')},[command('MOVEMENT',dict(src='A',dst='Y'),dict(epilogue=['acc_scale'],acc_scale=gain,output_dtype='i8'))]),'residual_scaled_i8')
    sumname=f'sum_{count}_relu{int(relu)}'
    sumsym=add(sumname,cb({'A':tensor(shape),'B':tensor(shape),'Y':tensor(shape,role='output')},[command('RESIDUAL_ADD',dict(lhs='A',rhs='B',dst='Y'),dict(lhs_scale=1.0,rhs_scale=1.0,bound_lsb=0,epilogue=['relu']if relu else[],output_dtype='i8'))]),'residual_integer_add')
    cpname=f'copy_{count}'
    cpsym=add(cpname,cb({'A':tensor(shape),'Y':tensor(shape,role='output')},[command('MOVEMENT',dict(src='A',dst='Y'),dict(epilogue=[],output_dtype='i8'))]),'alias_safe_copy')
    # F2: same-offset aliasing is safe for the tile-local sum (each tile fully read before written); partial overlap keeps the copy path.
    call=f'{sym}(a,temp_a); if(c==b||c+{count}<=b||b+{count}<=c){{ {sumsym}(temp_a,b,c); }} else {{ {sumsym}(temp_a,b,temp_b); {cpsym}(temp_b,c); }}'
   else:raise ValueError('unsupported original operation '+op)
   variants.append(dict(name=name,gain_bits=bits,gain=gain,relu=relu,call=call))
  wrappers.append(dict(entry=entry['original_symbol'],symbol=entry['replacement_symbol'],kind=entry['geometry']['op'],variants=variants))
 out=dict(schema='merlin.q1013.generated_provider_plan.v1',compiler=str(COMPILER),compiler_entry=pin(COMPILER/'compiler.py'),compiler_tuning=pin(COMPILER/'tuning.json'),producer=pin(__file__),contract=pin(ARGS.contract),kernels=list(kernels.values()),wrappers=wrappers,no_tensor_or_evaluator_payload_read=True,scope='Exact supplied shapes and original scalar gain bits. Generated arithmetic and schedules; wrappers dispatch/copy pointers only. Numerical equivalence not yet established.')
 (D/'plan.json').write_text(json.dumps(out,indent=2)+'\n');return out

def compile_one(row):
 name=row['name'];target=D/(name+'.target.mlir');ll=D/(name+'.ll');obj=D/(name+'.o')
 run([PYTHON,'-B',COMPILER/'compiler.py','--emit-target-artifact','--emit-command-buffer='+str(D/(name+'.cb.json')),row['source']['path']],name+'-lower',stdout=target)
 text=target.read_text();assert 'kernel_entry'in text
 target.write_text(text.replace('kernel_entry',row['symbol']).replace('kernel_complete','complete_'+name))
 run([TOOLS/'mlir-translate','--mlir-to-llvmir',target,'-o',ll],name+'-translate')
 run([TOOLS/'clang-23','--target=riscv64-unknown-elf','-march=rv64imafdc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax','-O3','-fno-vectorize','-fno-slp-vectorize','-ffunction-sections','-fdata-sections','-c',ll,'-o',obj],name+'-object')
 cbv=json.loads((D/(name+'.cb.json')).read_text());args=[a['tensor']for a in cbv['kernel_abi']['args']]
 wanted=['W','A','B','Y']if row['kind']in('conv2d','matmul')else['W','A','Y']if row['kind']=='global_average_pool'else['A','B','Y']if row['kind']=='residual_integer_add'else['A','Y']
 assert args==wanted,(name,args,wanted)
 return dict(name=name,object=pin(obj),argument_order=args,command_buffer=pin(D/(name+'.cb.json')),llvm=pin(ll),symbol=row['symbol'])

def finish(plan,results):
 declarations=[]
 for row in results:declarations.append('extern void '+row['symbol']+'('+','.join(['const void*']*(len(row['argument_order'])-1)+['void*'])+');')
 code='#include <stdint.h>\n#include <stdbool.h>\n'+ '\n'.join(declarations)+\
 '\nstatic int8_t temp_a[802816] __attribute__((aligned(64)));\nstatic int8_t temp_b[802816] __attribute__((aligned(64)));\nstatic const int8_t ones49[49] __attribute__((aligned(64)))={'+','.join(['1']*49)+'};\n'+\
 '__attribute__((noreturn,noinline)) static void fail(unsigned code) { __asm__ volatile("fence":::"memory"); *(volatile uint64_t*)(uintptr_t)0x80001000ULL=((uint64_t)code<<1)|1; for (;;) __asm__ volatile("wfi"); }\n'+\
 'static unsigned bits(const float *p){union{float f;unsigned u;}x;x.f=*p;return x.u;}\n'
 for i,w in enumerate(plan['wrappers']):
  if w['kind']in('conv2d','matmul'):
   signature='void *ctx,const float *gain,bool relu,const int8_t *a,const int8_t *w,const int32_t *b,int8_t *c'
  elif w['kind']=='global_average_pool':signature='void *ctx,const float *gain,int8_t *old_ones,const int8_t *a,int8_t *c'
  else:signature='void *ctx,const float *gain,bool relu,const int8_t *a,const int8_t *b,int8_t *c,int8_t *old_identity'
  code+='__attribute__((used,noinline,section(".text.provider_entry.'+f'{i:02d}'+'")))\nvoid '+w['symbol']+'('+signature+') {\n(void)ctx;\n'
  if w['kind']=='global_average_pool':code+=w['variants'][0]['call']+'return;\n'
  else:
   code+='unsigned g=bits(gain);\n'
   seen=set()
   for v in w['variants']:
    key=(v['gain_bits'],v['relu'])
    if key in seen:continue
    seen.add(key);code+=f'if(g==0x{v["gain_bits"]:08x}u && relu=={int(v["relu"])})'+'{'+v['call']+'return;}\n'
   code+='fail('+str(210+i)+');\n'
  code+='}\n'
 (D/'provider.c').write_text(code)
 run([GCC,'-march=rv64imafdc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax','-O3','-fno-builtin','-fno-tree-vectorize','-ffunction-sections','-fdata-sections','-c',D/'provider.c','-o',D/'provider.o'],'wrapper')
 (D/'provider.ld').write_text('OUTPUT_ARCH(riscv)\nENTRY(provider_fx_conv_1)\nSECTIONS { . = 0x100000000; .text : { KEEP(*(SORT_BY_NAME(.text.provider_entry.*))) *(.text*) } . = ALIGN(4096); .rodata : { *(.rodata*) *(.srodata*) } .data : { *(.data*) *(.sdata*) } .bss : { *(.bss*) *(.sbss*) *(COMMON) } /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) } }\n')
 run([GCC,'-march=rv64imafdc','-mabi=lp64d','-mcmodel=medany','-nostdlib','-nostartfiles','-Wl,--no-relax','-Wl,--gc-sections','-Wl,-Map='+str(D/'provider.map'),'-T',D/'provider.ld',D/'provider.o',*[r['object']['path']for r in results],'-lgcc','-o',D/'provider.elf'],'link')
 sys.path.insert(0,str(BASE));from append_provider import Elf
 e=Elf(D/'provider.elf');sy=e.symbols();rows=[dict(original_symbol=w['entry'],replacement_symbol=w['symbol'],address=sy[w['symbol']]['address'],size=sy[w['symbol']]['size'])for w in plan['wrappers']]
 assert all(0x100000000<=r['address']<0x100010000 for r in rows),rows
 result=dict(status='COMPILED_NOT_EXECUTED',plan=pin(D/'plan.json'),producer=pin(__file__),elf=pin(D/'provider.elf'),entries=rows,kernels=results,load_segments=e.loads,no_expected_outputs_or_tensor_payloads_read=True,remaining_gate='Original full-controller all1000logits numerical check; no performance or quality claim.')
 (D/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],elf=result['elf'],kernels=len(results))),flush=True)

if __name__=='__main__':
 phase=ARGS.phase
 if phase=='prepare':
  plan=prepare();print(json.dumps(dict(kernels=len(plan['kernels']),wrappers=len(plan['wrappers']))))
 elif phase=='build':
  plan=json.loads((D/'plan.json').read_text());results=[];failures=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
   jobs={pool.submit(compile_one,row):row['name']for row in plan['kernels']}
   for future in concurrent.futures.as_completed(jobs):
    try:row=future.result();results.append(row);print(row['name']+' compiled',flush=True)
    except Exception as exc:failures.append(dict(name=jobs[future],error=repr(exc)));print(jobs[future]+' FAILED '+repr(exc),flush=True)
    (D/'progress.json').write_text(json.dumps(dict(completed=len(results),failed=failures,total=len(jobs)),indent=2)+'\n')
  if failures:raise RuntimeError(json.dumps(failures))
  results.sort(key=lambda r:r['name']);finish(plan,results)
 else:raise ValueError('phase must be prepare or build')
