"""Keep exact instruction matches and named episode variants together."""
import collections,json,random,re
from pathlib import Path
from PIL import Image,ImageDraw
r=Path(__file__).resolve().parent
rows=[json.loads(l) for s in ('train','validation','test') for l in (r/(s+'.jsonl')).read_text().splitlines()]
parent={x['task_id']:x['task_id'] for x in rows}
def find(k):
    while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
    return k
def union(a,b):parent[find(a)]=find(b)
index={}
for x in rows:
    for key in ('instruction:'+re.sub('[^a-z0-9]','',x['task'].lower()),'family:'+re.sub(r'_ep\d+$','',x['task_id'])):
        if key in index:union(x['task_id'],index[key])
        else:index[key]=x['task_id']
groups=collections.defaultdict(list)
for x in rows:groups[find(x['task_id'])].append(x)
def select(keys):
    # Exact balanced subset sum; each entire task family is used at most once.
    prev={0:None};goal=500*501+500
    for key in keys:
        c=collections.Counter(x['label'] for x in groups[key]);a,b=c[0],c[1]
        if a>500 or b>500:continue
        for state in list(prev):
            x,y=divmod(state,501)
            if x+a>500 or y+b>500:continue
            nxt=(x+a)*501+y+b
            if nxt not in prev:prev[nxt]=(state,key)
        if goal in prev:
            chosen=[]
            while goal:
                goal,key=prev[goal];chosen.append(key)
            assert len(set(chosen))==len(chosen)
            return set(chosen)
    return None
for seed in range(30):
    keys=sorted(groups);random.Random(seed).shuffle(keys)
    test=select(keys)
    if not test:continue
    val=select([k for k in keys if k not in test])
    if val:break
else:raise RuntimeError('Could not find exact family-disjoint split; leave original files unchanged')
splits={'test':test,'validation':val,'train':set(groups)-test-val}
report=json.loads((r/'data-report.json').read_text())
report['split_strategy']='Union task directories by exact normalized instruction and _epN family; whole-group balanced subset selection'
report['split_seed']=seed;report['tasks']={};report['task_families']={}
for split,keys in splits.items():
    samples=[x for k in sorted(keys) for x in groups[k]];random.Random(71).shuffle(samples)
    assert len(samples)==(8000 if split=='train' else 1000)
    (r/(split+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in samples))
    report['tasks'][split]=sorted({x['task_id'] for x in samples});report['task_families'][split]=sorted(keys)
    audit=random.Random(17).sample(samples,48);sheet=Image.new('RGB',(1440,1632),'white');draw=ImageDraw.Draw(sheet)
    for i,x in enumerate(audit):
        im=Image.open(r/x['image']).convert('RGB');im.thumbnail((240,170));xx=i%6*240;yy=i//6*204
        sheet.paste(im,(xx,yy));draw.text((xx+2,yy+171),f'{i} label={x["label"]} {x["label_origin"][:16]}',fill='black')
    sheet.save(r/(split+'-audit.jpg'));(r/(split+'-audit.json')).write_text(json.dumps(audit,indent=2))
    print(split,len(samples),len(keys),dict(collections.Counter(x['label'] for x in samples)),flush=True)
report['exact_instruction_overlap']=0;report['named_episode_family_overlap']=0
(r/'data-report.json').write_text(json.dumps(report,indent=2))
