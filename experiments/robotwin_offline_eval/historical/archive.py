"""Persist a bounded, reproducible evaluation bundle in the user's own OSS prefix."""
from pathlib import Path
import json,tarfile,hashlib,shutil
R=Path('/tmp/robotwin-offline-eval-20261123')
A=Path('/mnt/oss/users/zyh/experiments/robotwin-offline-eval-20261123-v1')
assert (R/'summary.json').is_file()
names=['images','episodes','samples.jsonl','samples-unlabeled.jsonl','protocol.json','predictions.jsonl','summary.json','evaluate.py','eval.log','launch.json']
names += [p.name for p in sorted(R.glob('audit-*.jpg'))]
bundle=R/'evaluation-bundle.tar.gz'
with tarfile.open(bundle,'w:gz') as tf:
    for name in names:tf.add(R/name,arcname=name)
A.mkdir(exist_ok=True)
shutil.copyfile(bundle,A/bundle.name)
sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
(A/'bundle-checksum.json').write_text(json.dumps({'file':bundle.name,'sha256':sha,'bytes':bundle.stat().st_size},indent=2))
print(json.dumps({'archive':str(A/bundle.name),'bytes':bundle.stat().st_size,'sha256':sha}))
