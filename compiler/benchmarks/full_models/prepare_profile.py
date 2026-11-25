"""Export an exact measured compiler configuration into a fresh directory."""
import argparse, hashlib, io, json, subprocess, tarfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('profile', choices=['full-v1','combined-v3'])
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
repo=Path(__file__).resolve().parents[3]
metadata=repo/'experiment/full-model-optimization'
profile=json.loads((metadata/'profiles.json').read_text())['profiles'][a.profile]
output=a.output.resolve()
if output.exists(): raise ValueError('output must be fresh')
raw=subprocess.check_output(['git','-C',str(repo),'archive',profile['source_commit'],'compiler'])
output.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
    for member in archive.getmembers():
        parts=Path(member.name).parts
        if parts[0]!='compiler' or '..' in parts or member.issym() or member.islnk():
            raise ValueError('unsupported archive member: '+member.name)
        target=output.joinpath(*parts[1:])
        if member.isdir(): target.mkdir(parents=True,exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
            target.chmod(member.mode)
        else: raise ValueError('unsupported archive type')
(output/'tuning.json').write_bytes((metadata/profile['tuning']).read_bytes())
expected=json.loads((metadata/profile['inventory']).read_text())
actual=[dict(path=x.relative_to(output).as_posix(),sha256=hashlib.sha256(x.read_bytes()).hexdigest())
        for x in sorted(output.rglob('*')) if x.is_file()]
actual.sort(key=lambda r:r['path'])
if actual!=expected: raise ValueError('export differs from measured source inventory')
print(json.dumps(dict(status='verified',profile=a.profile,compiler=str(output),source_commit=profile['source_commit'],
                     tree_sha256=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest())))
