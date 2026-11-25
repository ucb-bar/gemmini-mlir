"""Check retained or newly produced model UART logs without launching hardware."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('model',choices=['resnet50','tinyllama'])
p.add_argument('console',type=Path)
a=p.parse_args(); text=a.console.read_text(errors='replace')
if a.model=='resnet50':
    mismatches=re.findall(r'Mismatching logits:\s*(\d+)\s*/\s*1000',text)
    cycles=re.findall(r'FM full model cycles:\s*(\d+)',text)
    if mismatches!=['0'] or len(cycles)!=1 or 'PASS' not in text or 'FAIL' in text:
        raise ValueError('missing or failing full-model check records')
    out=dict(model=a.model,checked_logits=1000,cycles=int(cycles[0]))
else:
    rows=re.findall(r'TINY_STRICT_SESSION_STEP step=(\d+) words=32000 errors=(\d+) hash=([0-9a-f]+) cycles=(\d+)',text)
    full=re.findall(r'TINY_STRICT_FULL (PASS|FAIL) exact_words=(\d+) errors=(\d+) prefill=128 cached=32 finalKV=160 compute_cycles=(\d+)',text)
    if len(rows)!=33 or [int(r[0])for r in rows]!=list(range(33)) or any(int(r[1])for r in rows) or len(full)!=1 or full[0][:3]!=('PASS','1056032','0'):
        raise ValueError('missing or failing complete-session checks')
    out=dict(model=a.model,checked_words=1056032,cycles=int(full[0][3]),hashes=[r[2]for r in rows])
if out['cycles']<=0: raise ValueError('nonpositive cycle count')
print(json.dumps(dict(status='console_checks_pass',**out,scope='Console numerics and timer only. Verify upload identity, simulator completion and hardware configuration separately.')))
