"""Disposable synthetic-input DDP backward check. Saves no learned weights."""
import os,torch,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image
from decider.vision.model import VisionDecisionModel
from decider.infer import Example,Q
from train import Forward
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
m=VisionDecisionModel('/mnt/data/share/checkpoints/Mapika/decider-2b-vision',grad_ckpt=False).cuda(rank)
m.lm.float()
for n,p in m.lm.named_parameters():
    if 'vision' in n or 'visual' in n:p.requires_grad_(False)
m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
d=DDP(Forward(m),device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True)
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-6)
for i in range(3):
    inp=m.prepare([(Image.new('RGB',(320,240),(90,90,90)),Example('Synthetic runtime check.',[Q('Choose A.',['A','B'],0)]))])
    lg=d(inp);loss=torch.nn.functional.cross_entropy(lg,inp['golds'].cuda(rank));loss.backward()
    assert torch.isfinite(loss);opt.step();opt.zero_grad(set_to_none=True)
    print('SMOKE',rank,i,float(loss),torch.cuda.max_memory_allocated()/2**30,flush=True)
dist.destroy_process_group()
