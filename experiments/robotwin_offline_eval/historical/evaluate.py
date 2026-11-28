"""Frozen checkpoint comparison, no API, training or simulator."""
import os,json,time,hashlib,gc,shutil
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from PIL import Image
from decider.vision.model import VisionDecisionModel
from decider.infer import Example,Q
ROOT=Path('/tmp/robotwin-offline-eval-20261123')
OPTIONS=['Continue executing the current plan.','Request a new VLA plan from the current observation.']
QUESTION='Does the current observation show a visible problem requiring correction of the ongoing execution? Choose whether to continue or request replanning.'
rows=[json.loads(x) for x in (ROOT/'samples.jsonl').read_text().splitlines()]
manifest_hash=hashlib.sha256((ROOT/'samples.jsonl').read_bytes()).hexdigest()
models={'original':'/mnt/data/share/checkpoints/Mapika/decider-2b-vision',
        'finetuned':'/tmp/decider-replan-20261123-v1/output/checkpoint-01500'}
predictions=[]
torch.manual_seed(20261123)
for name,path in models.items():
    start=time.monotonic();m=VisionDecisionModel(path,grad_ckpt=False).cuda().eval()
    print(json.dumps({'loaded':name,'seconds':time.monotonic()-start}),flush=True)
    for view in ['head','montage']:
        for i,r in enumerate(rows):
            with Image.open(ROOT/r['image' if view=='head' else 'montage']) as im:
                image=im.convert('RGB');image.thumbnail((384,288))
            results=[]
            # Fixed-order primary; reversed order is an independently reported robustness audit.
            for reverse in [False,True]:
                opts=OPTIONS[::-1] if reverse else OPTIONS
                inp=m.prepare([(image,Example('Task: '+r['task']+'\nThe image is the current robot observation.',[Q(QUESTION,opts,0)]))],max_ctx_tokens=768)
                torch.cuda.synchronize();start=time.monotonic()
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    probs=m.slot_logits(inp)[:,:2].float().softmax(-1)[0].cpu().tolist()
                torch.cuda.synchronize();seconds=time.monotonic()-start
                if reverse:probs=probs[::-1]
                results.append({'probabilities':probs,'prediction':int(probs[1]>probs[0]),'forward_seconds':seconds})
            record={'id':r['id'],'model':name,'view':view,'label':r['label'],
                    'episode_id':r['episode_id'],'task_id':r['task_id'],
                    'standard':results[0],'reversed':results[1]}
            predictions.append(record)
            with (ROOT/'predictions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps({'finished':name,'view':view,'n':len(rows)}),flush=True)
    del m;gc.collect();torch.cuda.empty_cache()
def metric(rs,order='standard'):
    cm=[[0,0],[0,0]]
    for r in rs:
        if r['label'] is not None:cm[r['label']][r[order]['prediction']]+=1
    n=sum(map(sum,cm));recalls=[cm[k][k]/sum(cm[k]) if sum(cm[k]) else None for k in [0,1]]
    return {'n':n,'confusion_true_rows_pred_columns':cm,'agreement_with_visual_labels':(cm[0][0]+cm[1][1])/n if n else None,
            'continue_recall':recalls[0],'replan_recall':recalls[1],
            'balanced_accuracy':sum(recalls)/2 if all(x is not None for x in recalls) else None,
            'always_continue_accuracy':sum(cm[0])/n if n else None,
            'predicted_replan_all_samples':sum(r[order]['prediction'] for r in rs),
            'option_order_agreement':sum(r['standard']['prediction']==r['reversed']['prediction'] for r in rs)/len(rs)}
summary={'label_manifest_sha256':manifest_hash,'models':models,'question':QUESTION,'options':OPTIONS,
         'label_kind':'assistant visual proxy, not human/counterfactual ground truth','metrics':{},'per_task':{}}
for name in models:
    for view in ['head','montage']:
        rs=[r for r in predictions if r['model']==name and r['view']==view]
        summary['metrics'][name+'_'+view]={order:metric(rs,order) for order in ['standard','reversed']}
        summary['per_task'][name+'_'+view]={task:metric([r for r in rs if r['task_id']==task]) for task in sorted({r['task_id'] for r in rs})}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
dest=Path('/mnt/oss/users/zyh/experiments/robotwin-offline-eval-20261123-v1');dest.mkdir(exist_ok=True)
for name in ['samples.jsonl','protocol.json','summary.json','predictions.jsonl','review.tar.gz']:
    shutil.copyfile(ROOT/name,dest/name)
print(json.dumps({'complete':True,'summary':summary['metrics'],'archive':str(dest)}),flush=True)
