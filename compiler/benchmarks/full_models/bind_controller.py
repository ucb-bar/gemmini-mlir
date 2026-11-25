"""Bind a generated provider to an exact externally supplied controller ELF."""
import argparse,json
from pathlib import Path
from append_provider import append,pin
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--contract',type=Path,required=True)
p.add_argument('--original',type=Path,required=True)
p.add_argument('--provider',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
m=json.loads(a.contract.read_text())
m.update(original=str(a.original.resolve(strict=True)),provider=str(a.provider.resolve(strict=True)),provider_sha256=pin(a.provider)['sha256'])
r=append(a.original,a.provider,m,a.output)
a.output.with_suffix('.append.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(dict(status='built_not_executed',elf=r['output'])))
