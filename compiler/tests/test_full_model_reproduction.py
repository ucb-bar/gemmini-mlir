"""Portable profile and evaluator failures must remain visible."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / 'compiler/benchmarks/full_models'

def invoke(script, *args):
    return subprocess.run([sys.executable, str(TOOLS/script), *map(str,args)],capture_output=True,text=True)

@pytest.mark.parametrize('profile',['full-v1','combined-v3'])
def test_measured_profile_exact_and_fresh(tmp_path,profile):
    destination=tmp_path/'compiler'
    result=invoke('prepare_profile.py',profile,'--output',destination)
    assert result.returncode==0,result.stderr
    d=json.loads(result.stdout)
    assert d['status']=='verified'
    expected=json.loads((ROOT/'experiment/full-model-optimization/profiles.json').read_text())['profiles'][profile]
    assert d['tree_sha256']==expected['source_tree_sha256']
    before=(destination/'tuning.json').read_bytes()
    assert invoke('prepare_profile.py',profile,'--output',destination).returncode!=0
    assert (destination/'tuning.json').read_bytes()==before

@pytest.mark.parametrize('model',['resnet50','tinyllama'])
def test_console_rejects_incomplete_or_wrong_results(tmp_path,model):
    console=tmp_path/'uart'
    for text in ['PASS\n','', 'Mismatching logits: 1 / 1000\nFM full model cycles: 100\nPASS\n']:
        console.write_text(text)
        assert invoke('check_console.py',model,console).returncode!=0

def test_resnet_reader_uses_complete_timer(tmp_path):
    console=tmp_path/'uart'
    console.write_text('Mismatching logits: 0 / 1000\nTotal cycles: 50\nFM full model cycles: 125\nPASS\n')
    result=invoke('check_console.py','resnet50',console)
    assert result.returncode==0
    assert json.loads(result.stdout)['cycles']==125

def test_jump_rejects_signed_rounding_overflow():
    spec=importlib.util.spec_from_file_location('append_provider_test',TOOLS/'append_provider.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert len(module.jump(0x80006a46,0x100000000))==8
    with pytest.raises(AssertionError):module.jump(0x80000000,0x100000000)

def test_wrong_original_hash_is_rejected_without_output(tmp_path):
    original=tmp_path/'missing-original.elf'
    manifest=tmp_path/'contract.json';manifest.write_text(json.dumps({'original_sha256':'0'*64,'patches':[]}))
    result=invoke('bind_controller.py','--contract',manifest,'--original',original,'--provider',original,'--output',tmp_path/'out.elf')
    assert result.returncode!=0
    assert not (tmp_path/'out.elf').exists()
