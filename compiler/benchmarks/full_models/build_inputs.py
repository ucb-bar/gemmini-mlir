"""Explicit paths for reproducible model-provider builds."""
import argparse
from pathlib import Path

def arguments(model):
    parser = argparse.ArgumentParser(description='Compile shape-only '+model+' provider, without model tensors or expected outputs.')
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--generic-library', type=Path, required=True)
    parser.add_argument('--candidate-python', type=Path, required=True)
    parser.add_argument('--llvm-bin', type=Path, required=True)
    parser.add_argument('--riscv-gcc', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    if model == 'resnet50':
        parser.add_argument('phase', choices=['prepare', 'build'])
        parser.add_argument('--contract', type=Path, required=True)
    args=parser.parse_args()
    for name in ['compiler','generic_library','candidate_python','llvm_bin','riscv_gcc']:
        value=getattr(args,name).resolve(strict=True)
        setattr(args,name,value)
    args.output=args.output.resolve()
    if model != 'resnet50' or args.phase=='prepare':
        args.output.mkdir(parents=True,exist_ok=False)
    elif not (args.output/'plan.json').is_file():
        parser.error('build requires a previously prepared output directory')
    return args
