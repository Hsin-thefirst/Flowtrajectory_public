import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from av2_data import Scenarios, collate
from experiment import atomic, load, log, save_json
from model_screen import Attention, StructuredFlow
from scale_experiment import evaluate
from train import move

ROOT=Path("runs/t3-x4")
ARMS=("A00","A10","A01","A11","G1","A01G1")
PROPOSAL_STEPS=5000
TOTAL_STEPS=25000

class SwiGLU(torch.nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.up = torch.nn.Linear(192, 1024)
        self.down = torch.nn.Linear(512, 192)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(self.dropout(torch.nn.functional.silu(gate) * value))


def add_gates(net):
    for layer in list(net.modules()):
        if isinstance(layer, Attention):
            layer.head_gate = torch.nn.Linear(layer.q.in_features, layer.heads)
            torch.nn.init.zeros_(layer.head_gate.weight)
            torch.nn.init.zeros_(layer.head_gate.bias)
            with torch.no_grad():
                layer.out.weight.mul_(2)


def setup(arm, seed=19, loop=False):
    torch.manual_seed(seed)
    net=StructuredFlow("base","refiner")
    net.residual_scale.copy_(load(Path("runs/scaling-t2/formal-base-refiner-19/best.pt"))["model"]["residual_scale"])
    net.scored_context=False
    net.direct_velocity=False
    net.ade_weight=0.
    net.actor_aux_weight=0.
    if arm in ("A10","A11"):
        add_gates(net)
    for mod in list(net.modules()):
        if isinstance(mod, Attention):
            mod.qk_norm=arm in ("A01","A11","A01G1")
        if arm in ("G1","A01G1") and hasattr(mod,"ff"):
            mod.ff=SwiGLU(.1 if len(mod.ff)==4 else 0.)
    if loop:
        net.scene_blocks = net.scene_blocks[:2]
    net=net.cuda()
    net.fm_rng=torch.Generator(device="cuda").manual_seed(191 + seed - 19)
    torch.manual_seed(193 + seed - 19)
    return net

def training_mode(net,arm):
    net.train()

def run(arm, seed=19, formal=False, tag=None, loop=False):
    assert arm in ARMS
    out=ROOT/(tag or arm)
    out.mkdir(exist_ok=True)
    done=out/"result.json"
    if done.exists(): return
    net=setup(arm,seed,loop)
    terminal_rng=torch.Generator(device="cuda").manual_seed(192 + seed - 19)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    limit=124960 if formal else TOTAL_STEPS
    proposal_steps=15620 if formal else PROPOSAL_STEPS
    check_every=3124 if formal else 2500
    sources=sorted((ROOT/"code").glob("*.py"))
    config=dict(arm=arm,seed=seed,formal=formal,loop=loop,initialization="from scratch; fixed inherited train-derived residual scale",
                updates=limit,proposal_steps=proposal_steps,terminal_active_from=proposal_steps+1,
                source_revision=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
                peak_lr=3e-4,warmup=1000,min_lr=1e-5,batch=64,micro=4,track_keyed_eval_noise_scale=0.,
                gate=arm in ("A10","A11"),qk_norm=arm in ("A01","A11","A01G1"),ffn="SwiGLU-512" if arm in ("G1","A01G1") else "GELU-768",
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),nfe=4)
    cfg_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save_json(out/"config.json",dict(config,config_hash=cfg_id))
    train=Scenarios("data/av2/train.tar",structured_map=True)
    assert train.scene_ids==load(Path("runs/t3-screen/training-scene-order.pt"))
    val=Scenarios("data/av2/val.tar",structured_map=True,return_ids=True)
    manifest=load(Path("runs/terminal-v1/baseline.pt"))
    assert val.scene_ids==manifest["scenes"]
    groups=math.ceil(len(train)/64) if formal else len(train)//64
    step=0
    best=float("inf")
    latest=out/"latest.pt"
    if latest.exists():
        ck=load(latest)
        assert ck["config_hash"]==cfg_id
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu"]);torch.cuda.set_rng_state(ck["cuda"])
        net.fm_rng.set_state(ck["fm"]);terminal_rng.set_state(ck["terminal"])
        step,best=ck["step"],ck["best"]
        del ck
    def save(path):
        state=dict(config_hash=cfg_id,config=config,step=step,best=best,model=net.state_dict(),optimizer=opt.state_dict(),
                   cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),fm=net.fm_rng.get_state(),terminal=terminal_rng.get_state())
        atomic(path,lambda f:torch.save(state,f))
    start=time.monotonic()
    log(out/"metrics.jsonl",event="resume",step=step,config_hash=cfg_id)
    while step<limit:
        epoch,offset=divmod(step,groups)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(10000+seed+epoch))
        order=order[offset*64:min(groups,offset+limit-step)*64].tolist()
        loader=DataLoader(train,sampler=order,batch_size=4,num_workers=4,pin_memory=True,collate_fn=collate,
                          generator=torch.Generator().manual_seed(100+seed+epoch))
        training_mode(net,arm)
        totals={}
        for i,raw in enumerate(loader,1):
            scene,target,mask=move(raw,torch.device("cuda"))
            phase="proposal" if step<proposal_steps else "joint"
            temperature=max(.03,.4*(1-step/limit)**2)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=net.loss(scene,target,mask,phase,terminal_rng,temperature,1.)
            batch_target=min(64, len(train)-(step % groups)*64)
            fraction=len(target)/batch_target
            (loss["loss"]*fraction).backward()
            for key,t in loss.items(): totals[key]=totals.get(key,0.)+t.detach()*fraction
            if i%16 and i<len(loader): continue
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if step==0:
                assert float(norm)>0
            frac=min(1.,max(0.,(step-1000)/(limit-1001)))
            lr=3e-4*(step+1)/1000 if step<1000 else 1e-5 + .5*2.9e-4*(1+math.cos(math.pi*frac))
            opt.param_groups[0]["lr"]=lr
            opt.step();opt.zero_grad(set_to_none=True);step+=1
            if step==1 or step%16==0:
                log(out/"metrics.jsonl",event="update",step=step,lr=lr,phase=phase,active_fm=0,active_terminal=max(0,step-proposal_steps),seconds_session=time.monotonic()-start,**{k:v.item() for k,v in totals.items()})
            totals={}
            if step%check_every==0:
                attention={k:m for k,m in net.named_modules() if isinstance(m, Attention)}
                for m in attention.values(): m.capture_logits=True
                stats=evaluate(net,val,manifest["dev"],4,config["track_keyed_eval_noise_scale"],torch.device("cuda"))
                stats["attention_sample"]={k:m.logit_stats for k,m in attention.items()}
                atomic(out/f"dev-{step}.pt",lambda f:torch.save(stats,f))
                score=stats["metrics"]["minFDE"]
                if score<best:
                    best=score;save(out/"best.pt")
                log(out/"metrics.jsonl",event="validation",step=step,**stats["metrics"],actor_oracle=stats["coverage"][:,0].mean().item(),joint_minus_actor=stats["coverage"][:,1].mean().item(),duplicate_rate=stats["coverage"][:,2].mean().item())
                training_mode(net,arm)
            if step%64==0 or step%check_every==0 or step==1: save(latest)
    result=dict(train_seconds=time.monotonic()-start,step=step,best_dev_minFDE=best,config_hash=cfg_id,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    if formal:
        selected=load(out/"best.pt")
        net.load_state_dict(selected["model"])
        full=evaluate(net,val,range(len(val)),4,0.,torch.device("cuda"))
        atomic(out/"full.pt",lambda f:torch.save(full,f))
        result.update(selected_step=selected["step"],full=full["metrics"])
    save_json(done,result)
if __name__=="__main__":
    run(sys.argv[1])


