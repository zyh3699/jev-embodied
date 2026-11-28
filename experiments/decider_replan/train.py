"""Two-GPU supervised intervention-proxy fine-tuning; no simulator or paid API."""
import argparse, contextlib, json, math, os, random, shutil, tarfile, time
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image
from decider.vision.model import VisionDecisionModel
from decider.infer import Example,Q

OPTIONS=['Continue executing the current plan.','Request a new VLA plan from the current observation.']
QUESTION='Does the current observation show a visible problem requiring correction of the ongoing execution? Choose whether to continue or request replanning.'
class Forward(torch.nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):return self.m.slot_logits(x)[:,:2]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--model',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--archive',required=True)
    ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--accum',type=int,default=4);ap.add_argument('--lr',type=float,default=5e-6)
    a=ap.parse_args();rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local);dist.init_process_group('nccl');torch.manual_seed(20261123)
    root=Path(a.data);out=Path(a.out);archive=Path(a.archive)
    if rank==0:out.mkdir(parents=True,exist_ok=True);archive.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    def log(**x):
        if rank==0:
            x['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());print(json.dumps(x),flush=True)
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
            # Small, bounded snapshots; no high-frequency frame writes to OSS.
            if x.get('step',0)%20==0 or x.get('event')!='train':
                p=archive/'status.json';p.write_text(json.dumps(x,indent=2))
                shutil.copyfile(out/'metrics.jsonl',archive/'metrics.jsonl')
    rows={s:[json.loads(x) for x in (root/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation','test']}
    assert [len(rows[s]) for s in ('train','validation','test')]==[8000,1000,1000]
    sets=[{r['task_id'] for r in rows[s]} for s in ('train','validation','test')]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    m=VisionDecisionModel(a.model,grad_ckpt=False).cuda(local)
    m.lm.float()  # FP32 trainable/master weights and Adam states; BF16 autocast for compute.
    for n,p in m.lm.named_parameters():
        if 'visual' in n or 'vision' in n:p.requires_grad_(False)
    m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    ddp=DDP(Forward(m),device_ids=[local],broadcast_buffers=False,find_unused_parameters=True)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr,betas=(.9,.95))
    log(event='loaded',world=world,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),args=vars(a),
        supervision='weak intervention proxy; not a causal success or replanning-benefit label')
    def prepare(batch,shuffle=False,rng=None):
        exs=[]
        for r in batch:
            with Image.open(root/r['image']) as im:
                image=im.convert('RGB');image.thumbnail((384,288))
            options=OPTIONS.copy();gold=r['label']
            if shuffle and rng.random()<.5:options.reverse();gold=1-gold
            exs.append((image,Example('Task: '+r['task']+'\nThe image is the current robot observation.',[Q(QUESTION,options,gold)])))
        return m.prepare(exs,max_ctx_tokens=768)
    @torch.no_grad()
    def evaluate(split,step,limit=None):
        m.eval();data=rows[split][:limit] if limit else rows[split];part=data[rank::world]
        cm=torch.zeros((2,2),device=local,dtype=torch.long);nll=torch.zeros(2,device=local)
        for start in range(0,len(part),a.batch):
            inp=prepare(part[start:start+a.batch])
            with torch.autocast('cuda',dtype=torch.bfloat16):lg=m.slot_logits(inp)[:,:2]
            y=inp['golds'].to(local);pred=lg.argmax(-1)
            for t,p in zip(y,pred):cm[t,p]+=1
            nll[0]+=F.cross_entropy(lg,y,reduction='sum');nll[1]+=len(y)
        dist.all_reduce(cm);dist.all_reduce(nll)
        log(event='eval',split=split,step=step,n=int(nll[1]),loss=float(nll[0]/nll[1]),
            accuracy=float(cm.diag().sum()/cm.sum()),confusion=cm.cpu().tolist(),
            false_positive_rate=float(cm[0,1]/cm[0].sum().clamp_min(1)),false_negative_rate=float(cm[1,0]/cm[1].sum().clamp_min(1)))
        m.train()
    def save(step,epoch):
        dist.barrier()
        if rank==0:
            dest=out/('checkpoint-%05d'%step);dest.mkdir(exist_ok=True)
            state={k:(v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k,v in m.lm.state_dict().items()}
            m.lm.save_pretrained(dest,state_dict=state);del state
            m.proc.save_pretrained(dest)
            for f in ('decider_config.json',):
                p=Path(a.model)/f
                if p.exists():shutil.copyfile(p,dest/f)
            # Weight-only portable checkpoints keep the archive bounded; no exact optimizer resume claim.
            (dest/'training_metadata.json').write_text(json.dumps({'args':vars(a),'step':step,'question':QUESTION,'options':OPTIONS,'label_semantics':'weak intervention proxy'},indent=2))
            tar=out/(dest.name+'.tar')
            with tarfile.open(tar,'w') as tf:tf.add(dest,arcname=dest.name)
            shutil.copyfile(tar,archive/tar.name)
            log(event='checkpoint',step=step,path=str(archive/tar.name))
        dist.barrier()
    evaluate('validation',0);evaluate('test',0)
    updates_per_epoch=math.ceil(math.ceil(len(rows['train'])/world/a.batch)/a.accum)
    total=updates_per_epoch*a.epochs;step=0;t0=time.time();opt.zero_grad(set_to_none=True)
    for epoch in range(a.epochs):
        rng=random.Random(123+epoch);order=list(range(len(rows['train'])));rng.shuffle(order);part=order[rank::world]
        micro_batches=[part[i:i+a.batch] for i in range(0,len(part),a.batch)]
        for start in range(0,len(micro_batches),a.accum):
            group=micro_batches[start:start+a.accum];acc_loss=torch.zeros(1,device=local)
            for j,idx in enumerate(group):
                batch=[rows['train'][i] for i in idx];inp=prepare(batch,True,rng)
                sync=contextlib.nullcontext() if j==len(group)-1 else ddp.no_sync()
                with sync:
                    logits=ddp(inp);y=inp['golds'].to(local);weights=torch.tensor([r['weight'] for r in batch],device=local)
                    loss=(F.cross_entropy(logits,y,reduction='none')*weights).mean()
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
                    (loss/len(group)).backward();acc_loss+=loss.detach()/len(group)
            step+=1;lr=a.lr*min(step/30,1)*.5*(1+math.cos(math.pi*max(0,step-30)/max(1,total-30)))
            for g in opt.param_groups:g['lr']=lr
            gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            if not torch.isfinite(gn):raise RuntimeError('Non-finite gradient')
            opt.step();opt.zero_grad(set_to_none=True);dist.all_reduce(acc_loss);acc_loss/=world
            if step<=5 or step%10==0:log(event='train',step=step,total_steps=total,epoch=epoch,loss=float(acc_loss),grad_norm=float(gn),lr=lr,elapsed_seconds=time.time()-t0,memory_GiB=torch.cuda.max_memory_allocated()/2**30)
            if step==20 or step%250==0:save(step,epoch);evaluate('validation',step)
        if step%250:save(step,epoch);evaluate('validation',step)
    evaluate('test',step);log(event='complete',step=step);dist.destroy_process_group()
if __name__=='__main__':main()
