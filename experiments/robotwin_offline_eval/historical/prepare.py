"""Read one historical tar sequentially; never infer frame labels from episode outcome."""
import hashlib, json, tarfile, shutil, math
from pathlib import Path
from collections import defaultdict
ROOT=Path('/mnt/oss/users/zyh/experiments/robotwin2-full50-v1/full-clean-20261024T132502-8737a7')
OUT=Path('/tmp/robotwin-offline-eval-20261123')
OUT.mkdir(exist_ok=True)
rows=json.loads((ROOT/'report.json').read_text())['rows']
groups=defaultdict(list)
for r in rows:
    if r['mode']=='pi05-native' and r['status'] in ('success','native_step_budget'):
        groups[r['case']['task']].append(r)
eligible=[k for k,v in groups.items() if {r['success'] for r in v}=={True,False}]
tasks=sorted(eligible,key=lambda x:hashlib.sha256(('20261123:'+x).encode()).hexdigest())[:12]
selected=[]
for task in tasks:
    for success in (True,False):
        selected.append(min((r for r in groups[task] if r['success']==success),key=lambda x:x['case']['seed']))
wanted={f"output/evaluation/{r['id']}--pi05-native/{f}":r for r in selected for f in ('rollout.mp4','result.json')}
found={name for name,r in wanted.items() if (OUT/'episodes'/r['id']/Path(name).name).is_file()}
print(json.dumps({'tasks':tasks,'selected_episodes':len(selected)}),flush=True)
with tarfile.open(ROOT/'lane-00/results.tar.gz','r|gz') as tf:
    for m in tf:
        if len(found)==len(wanted):break
        name=m.name.removeprefix('./')
        if name not in wanted:continue
        assert m.isfile() and m.size<50_000_000
        r=wanted[name];dest=OUT/'episodes'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        with tf.extractfile(m) as src, (dest/Path(name).name).open('wb') as dst:shutil.copyfileobj(src,dst)
        found.add(name)
        if len(found)%8==0:print(json.dumps({'members_read':len(found),'total':len(wanted)}),flush=True)
        if len(found)==len(wanted):break
assert found==set(wanted),(set(wanted)-found)
import imageio_ffmpeg
from PIL import Image,ImageDraw
samples=[]
for ep,r in enumerate(selected):
    d=OUT/'episodes'/r['id'];record=json.loads((d/'result.json').read_text())
    assert record['steps']==r['steps'] and record['success']==r['success']
    reader=imageio_ffmpeg.read_frames(str(d/'rollout.mp4'),pix_fmt='rgb24');meta=next(reader)
    frames=[Image.frombytes('RGB',meta['size'],b) for b in reader]
    assert len(frames)==1+math.ceil(r['steps']/10),(r['id'],len(frames),r['steps'])
    # Annotation sees only past/current views and task, never predictions or future frames.
    sheet=Image.new('RGB',(1152,3*242+60),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,5),r['case']['task']+' / episode '+str(ep),fill='black')
    prompt=r['case']['prompt']
    for off in range(0,len(prompt),140):draw.text((8,20+12*(off//140)),prompt[off:off+140],fill='black')
    for j,fraction in enumerate((.35,.65,.85)):
        # A nonempty old-action queue, before a 50-step native refresh.
        steps=[e['step'] for e in record['events'] if 0<e.get('prediction_age',0)<50 and e['step']<r['steps']]
        step=min(steps,key=lambda s:(abs(s-r['steps']*fraction),s))
        sid='rw-%03d'%(len(samples)+1)
        now=frames[step//10].crop((0,24,576,216))
        past=frames[max(0,step//10-2)].crop((0,24,576,216))
        imdir=OUT/'images';imdir.mkdir(exist_ok=True)
        now.save(imdir/(sid+'-current.png'));now.crop((0,0,192,192)).save(imdir/(sid+'-head.png'))
        past.save(imdir/(sid+'-past.png'))
        y=60+j*242
        draw.text((8,y),sid+' / step '+str(step)+' / PAST (left), CURRENT (right)',fill='black')
        sheet.paste(past,(0,y+20));sheet.paste(now,(576,y+20))
        samples.append({'id':sid,'task':prompt,'task_id':r['case']['task'],'episode_id':r['id'],
                        'step':step,'past_step':max(0,step-20),'label':None,
                        'image':'images/'+sid+'-head.png','montage':'images/'+sid+'-current.png',
                        'historical_success_audit_only':r['success'],
                        'source_member':f"output/evaluation/{r['id']}--pi05-native/rollout.mp4",
                        'video_sha256':hashlib.sha256((d/'rollout.mp4').read_bytes()).hexdigest()})
    sheet.save(OUT/('audit-%02d.jpg'%ep),quality=92)
(OUT/'samples-unlabeled.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in samples))
(OUT/'protocol.json').write_text(json.dumps({'source':str(ROOT),'seed':20261123,'tasks':tasks,'episodes':24,
 'sample_count':len(samples),'sampling':'12 deterministic hash-selected tasks with both native successes and failures; earliest seed per outcome; 35/65/85 percent episode progress nearest nonempty-queue checkpoint',
 'annotation':'Assistant visual review before predictions, using task and past/current images; unknown excluded; no API pseudo-labels, no episode-outcome-to-frame-label mapping',
 'primary_input':'Current head-camera image + task; same training question/options; no state, future or past frames',
 'secondary_input':'Current 3-camera montage + task; view-format sensitivity only',
 'limitations':['Selected success/failure-balanced episodes, not a random deployment sample','Visible correction-needed proxy, not counterfactual replanning benefit','Repeated samples within episodes are correlated','Assistant labels require independent human validation']},indent=2))
with tarfile.open(OUT/'review.tar.gz','w:gz') as tf:
    for p in [*OUT.glob('audit-*.jpg'),OUT/'samples-unlabeled.jsonl',OUT/'protocol.json']:
        tf.add(p,arcname=p.name)
print(json.dumps({'prepared':len(samples),'review':str(OUT/'review.tar.gz')}),flush=True)
