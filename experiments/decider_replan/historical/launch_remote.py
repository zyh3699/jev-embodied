"""Launch only after the complete dataset has been transferred and verified."""
import hashlib,json,os,shutil,subprocess,tarfile,time
from pathlib import Path
root=Path('/tmp/decider-replan-20261123-v1')
memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
assert len(memory.splitlines())==2 and all(int(x)>70000 for x in memory.splitlines()), 'GPU memory changed; do not start'
personal=Path('/mnt/oss/users/zyh')
archive=personal/'experiments/decider-replan-20261123-v1'
dataset_archive=root/'dataset.tar'
with tarfile.open(dataset_archive) as tf:
    for m in tf.getmembers():
        p=Path(m.name)
        assert not p.is_absolute() and '..' not in p.parts and not m.issym() and not m.islnk()
    tf.extractall(root/'data',filter='data')
data=root/'data'
seen=set();tasksets=[]
for split,n in [('train',8000),('validation',1000),('test',1000)]:
    rows=[json.loads(x) for x in (data/(split+'.jsonl')).read_text().splitlines()]
    assert len(rows)==n
    tasksets.append({r['task_id'] for r in rows})
    for r in rows:
        digest=hashlib.sha256((data/r['image']).read_bytes()).hexdigest()
        assert digest==r['sha256'] and digest not in seen
        seen.add(digest)
assert not(tasksets[0]&tasksets[1] or tasksets[0]&tasksets[2] or tasksets[1]&tasksets[2])
archive.mkdir(exist_ok=False)
data_dest=personal/'data/replan-10k-20261123-v1';data_dest.mkdir(exist_ok=False)
shutil.copyfile(dataset_archive,data_dest/'dataset.tar')
for name in ['train.jsonl','validation.jsonl','test.jsonl','data-report.json']:
    shutil.copyfile(data/name,data_dest/name)
release=personal/'releases/decider-replan-20261123-v1'
shutil.copyfile(root/'code/train.py',release/'train_verified.py')
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='0,1',
    TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',
    PYTHONPATH='/mnt/oss/users/zyh/releases/jev-adaptive-20261016/third_party/decider')
cmd=['/tmp/phase2-bootstrap/venvs/vlm/bin/python','-m','torch.distributed.run','--standalone','--nproc_per_node=2',
    str(root/'code/train.py'),'--data',str(data),'--model','/mnt/data/share/checkpoints/Mapika/decider-2b-vision',
    '--out',str(root/'output'),'--archive',str(archive)]
with (root/'train.log').open('xb') as f:
    p=subprocess.Popen(cmd,cwd=root/'code',env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
info=dict(pid=p.pid,command=cmd,log=str(root/'train.log'),data=str(data_dest),results=str(archive),
    dataset_sha256=hashlib.sha256(dataset_archive.read_bytes()).hexdigest(),started_unix=time.time())
(archive/'launch.json').write_text(json.dumps(info,indent=2));(root/'launch.json').write_text(json.dumps(info,indent=2))
print(json.dumps(info,indent=2))
