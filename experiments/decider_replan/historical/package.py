import hashlib,json,tarfile
from pathlib import Path
r=Path(__file__).resolve().parent
report=json.loads((r/'data-report.json').read_text());assert report['total']==10000
files=set()
for split,n in [('train',8000),('validation',1000),('test',1000)]:
    rows=[json.loads(x) for x in (r/(split+'.jsonl')).read_text().splitlines()];assert len(rows)==n
    files.update(x['image'] for x in rows)
assert len(files)==10000
with tarfile.open(r/'dataset.tar','w') as tf:
    for f in sorted(files):tf.add(r/f,arcname=f)
    for split in ('train','validation','test'):
        for suffix in ('.jsonl','-audit.jpg','-audit.json'):tf.add(r/(split+suffix),arcname=split+suffix)
    for f in ('data-report.json','prepare.py','resplit.py','annotations.jsonl','benchmark.json'):tf.add(r/f,arcname=f)
p=r/'dataset.tar';h=hashlib.sha256()
with p.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
(r/'dataset.sha256').write_text(h.hexdigest()+'  dataset.tar\n')
print('PACKAGE',p.stat().st_size,h.hexdigest())
