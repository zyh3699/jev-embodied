"""Build a task-disjoint, explicitly weak-supervised intervention dataset."""
import collections, concurrent.futures, hashlib, io, json, random, re, subprocess, time
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
BASE = 'https://huggingface.co/datasets/sii-rhos-ai/ViFailback-Dataset/resolve/main/'
def episode(path):
    m = re.search(r'annotated_data/([^/]+)/(?:frames|videos)/episode_(\d+)', path)
    return (m[1], 'episode_'+m[2]) if m else None
bench = json.loads((ROOT/'benchmark.json').read_text())
excluded = set()
def walk(x):
    if isinstance(x,str):
        for m in re.finditer(r'annotated_data/([^/]+)/(?:frames|videos)/episode_(\d+)',x):
            excluded.add((m[1],'episode_'+m[2]))
    elif isinstance(x,list):
        for v in x: walk(v)
    elif isinstance(x,dict):
        for v in x.values(): walk(v)
walk(bench)
assert 500 <= len(excluded) <= 550, len(excluded)  # exclude every referenced episode, including distractors
pools=collections.defaultdict(list)
for line in (ROOT/'annotations.jsonl').read_text().splitlines():
    row=json.loads(line); a=row['annotation']; task=row['source_task']; ep=row['source_episode']
    if (task,ep) in excluded: continue
    candidates=[]
    if row['episode_success']=='success':
        for p in a['images'][1:-1]:
            if 'keyframe' not in p: candidates.append((p,0,'successful_episode_middle_frame',0.5))
    elif a.get('failure_type') in ('gripper 6d-pose','gripper state'):
        for kind,field in [('correct','correction'),('avoid','avoidance')]:
            guidance=' '.join(x.get('low_level','') for x in a.get(field,[]))
            if not guidance or re.search(r'hold still|keep still|wait|remain|maintain',guidance,re.I): continue
            for k in a.get('keyframe',[]):
                p=k.get(kind+'_keyframe')
                if p and '_annotations' not in p:
                    candidates.append((p,1,'human_'+kind+'_keyframe',1.0 if kind=='correct' else 0.7))
    for path,label,origin,weight in candidates:
        pools[task].append(dict(source=path,task_id=task,episode=ep,task=a['task'],label=label,
                                label_origin=origin,weight=weight,label_semantics='intervention_proxy_not_counterfactual'))
tasks=sorted(pools)
for seed in range(10000):
    rng=random.Random(seed); order=tasks.copy(); rng.shuffle(order)
    splits={'validation':order[:12],'test':order[12:24],'train':order[24:]}
    targets={'train':4000,'validation':500,'test':500}
    available={s:collections.Counter(r['label'] for t in ts for r in pools[t]) for s,ts in splits.items()}
    if all(available[s][y]>=n+30 for s,n in targets.items() for y in (0,1)):break
else: raise RuntimeError('Insufficient distinct eligible samples; do not pad with duplicates')
print('SPLIT',seed,available,flush=True)
(ROOT/'images').mkdir(exist_ok=True)
def fetch(row):
    name=hashlib.sha256(row['source'].encode()).hexdigest()[:24]+'.jpg'; dest=ROOT/'images'/name
    if not dest.exists():return None  # parallel curl already retried; backfill from distinct eligible samples
    for attempt in range(4):
        if not dest.exists():
            p=subprocess.run(['curl','-fLsS','--connect-timeout','10','--max-time','45',BASE+row['source'],'-o',str(dest)+'.part'],capture_output=True)
            if p.returncode==0: Path(str(dest)+'.part').replace(dest)
        try:
            raw=dest.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            return dict(row,image='images/'+name,sha256=hashlib.sha256(raw).hexdigest())
        except (OSError,ValueError):
            if dest.exists(): dest.unlink()
            time.sleep(attempt+1)
    return None
seen=set(); manifests={}; failed=0
for split in ('test','validation','train'):
    rows=[]
    for label in (0,1):
        candidates=[r for t in splits[split] for r in pools[t] if r['label']==label]
        rng=random.Random(20261123+label); rng.shuffle(candidates)
        # Round-robin episodes prevents one long episode dominating the sample.
        grouped=collections.defaultdict(list)
        for r in candidates:grouped[(r['task_id'],r['episode'])].append(r)
        candidates=[]
        while grouped:
            for k in list(grouped):
                candidates.append(grouped[k].pop())
                if not grouped[k]:del grouped[k]
        kept=[]; offset=0
        while len(kept)<targets[split] and offset<len(candidates):
            batch=candidates[offset:offset+min(200,targets[split]-len(kept))];offset+=len(batch)
            command=['curl','-4','--http1.1','--parallel','--parallel-max','16','-fLsS','--connect-timeout','5','--max-time','20','--retry','2','--retry-all-errors']
            destinations=[]
            for row in batch:
                name=hashlib.sha256(row['source'].encode()).hexdigest()[:24]+'.jpg';dest=ROOT/'images'/name
                if not dest.exists():
                    command.extend(['-o',str(dest)+'.part',BASE+row['source']]);destinations.append(dest)
            if destinations:
                with (ROOT/'download-errors.log').open('a') as err:subprocess.run(command,stdout=subprocess.DEVNULL,stderr=err)
                for dest in destinations:
                    part=Path(str(dest)+'.part')
                    if part.exists():
                        try:
                            with Image.open(part) as im:im.verify()
                            part.replace(dest)
                        except (OSError,ValueError):pass
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for r in ex.map(fetch,batch):
                    if r is None:failed+=1;continue
                    if r['sha256'] in seen:continue
                    seen.add(r['sha256']);kept.append(r)
            print('DOWNLOAD',split,label,len(kept),'/',targets[split],'failures',failed,flush=True)
        assert len(kept)==targets[split],(split,label,len(kept))
        rows.extend(kept)
    random.Random(71).shuffle(rows);manifests[split]=rows
    (ROOT/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    audit=random.Random(17).sample(rows,min(48,len(rows)))
    sheet=Image.new('RGB',(6*240,8*204),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(audit):
        im=Image.open(ROOT/r['image']).convert('RGB');im.thumbnail((240,170))
        x=(i%6)*240;y=(i//6)*204;sheet.paste(im,(x,y));draw.text((x+2,y+171),f'{i} label={r["label"]} {r["label_origin"][:16]}',fill='black')
    sheet.save(ROOT/(split+'-audit.jpg'))
    (ROOT/(split+'-audit.json')).write_text(json.dumps(audit,indent=2))
report=dict(total=10000,counts={s:len(v) for s,v in manifests.items()},split_seed=seed,
 tasks=splits,excluded_official_benchmark_episodes=len(excluded),download_failures=failed,
 unique_image_hashes=len(seen),supervision='weak intervention proxies; negative frames inherit successful-episode context, not per-frame expert truth',
 no_paid_label_api=True,not_a_causal_replanning_benefit_dataset=True)
(ROOT/'data-report.json').write_text(json.dumps(report,indent=2));print('READY',json.dumps(report),flush=True)
