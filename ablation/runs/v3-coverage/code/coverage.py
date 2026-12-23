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

ROOT=Path("runs/v3-coverage")
ARMS=("W00","W10","W01","W11")
PROPOSAL_STEPS=5000
TOTAL_STEPS=25000

def setup(arm):
    torch.manual_seed(19)
    net=StructuredFlow("base","refiner")
    net.residual_scale.copy_(load(Path("runs/scaling-v2/formal-base-refiner-19/best.pt"))["model"]["residual_scale"])
    net.scored_context=False
    net.direct_velocity=False
    net.ade_weight=0.
    net.actor_aux_weight=.1 if arm[-1]=="1" else 0.
    if arm[1]=="1":
        net.mode_attention=Attention(192,6)
        net.mode_norm=torch.nn.LayerNorm(192)
        torch.nn.init.zeros_(net.mode_attention.out.weight)
        torch.nn.init.zeros_(net.mode_attention.out.bias)
    net=net.cuda()
    net.fm_rng=torch.Generator(device="cuda").manual_seed(191)
    torch.manual_seed(193)
    return net

def training_mode(net,arm):
    net.train()

def run(arm):
    assert arm in ARMS
    out=ROOT/arm
    out.mkdir(exist_ok=True)
    done=out/"result.json"
    if done.exists(): return
    net=setup(arm)
    terminal_rng=torch.Generator(device="cuda").manual_seed(192)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    limit=TOTAL_STEPS
    sources=sorted((ROOT/"code").glob("*.py"))
    config=dict(arm=arm,seed=19,initialization="from scratch; fixed inherited train-derived residual scale",
                updates=limit,proposal_steps=PROPOSAL_STEPS,terminal_active_from=PROPOSAL_STEPS+1,
                source_revision=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
                peak_lr=3e-4,warmup=1000,min_lr=1e-5,batch=64,micro=4,track_keyed_eval_noise_scale=0.,
                actor_aux_weight=net.actor_aux_weight,mode_attention=hasattr(net,"mode_attention"),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),nfe=4)
    cfg_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save_json(out/"config.json",dict(config,config_hash=cfg_id))
    train=Scenarios("data/av2/train.tar",structured_map=True)
    assert train.scene_ids==load(Path("runs/v3-screen/training-scene-order.pt"))
    val=Scenarios("data/av2/val.tar",structured_map=True,return_ids=True)
    manifest=load(Path("runs/terminal-v1/baseline.pt"))
    assert val.scene_ids==manifest["scenes"]
    groups=len(train)//64
    step=0
    best=float("inf")
    latest=out/"latest.pt"
    if latest.exists():
        ck=load(latest)
        if ck["config_hash"] != cfg_id:

            legacy_config = dict(config, source_revision="e40aa667c1a4a909892f0ee886d91533e41f99e137194fa86a0b4df00eca2782")
            legacy_id = hashlib.sha256(json.dumps(legacy_config, sort_keys=True).encode()).hexdigest()
            assert ck["config_hash"] == legacy_id
            log(out/"metrics.jsonl", event="validation_compatibility_migration", step=ck["step"],
                previous_config_hash=legacy_id, config_hash=cfg_id)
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
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(10019+epoch))
        order=order[offset*64:min(groups,offset+limit-step)*64].tolist()
        loader=DataLoader(train,sampler=order,batch_size=4,num_workers=4,pin_memory=True,collate_fn=collate,
                          generator=torch.Generator().manual_seed(119+epoch))
        training_mode(net,arm)
        totals={}
        for i,raw in enumerate(loader,1):
            scene,target,mask=move(raw,torch.device("cuda"))
            phase="proposal" if step<PROPOSAL_STEPS else "joint"
            temperature=max(.03,.4*(1-step/limit)**2)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=net.loss(scene,target,mask,phase,terminal_rng,temperature,1.)
            (loss["loss"]/16).backward()
            for key,t in loss.items(): totals[key]=totals.get(key,0.)+t.detach()/16
            if i%16: continue
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if step==0:
                assert float(norm)>0
            frac=min(1.,max(0.,(step-1000)/(limit-1001)))
            lr=3e-4*(step+1)/1000 if step<1000 else 1e-5 + .5*2.9e-4*(1+math.cos(math.pi*frac))
            opt.param_groups[0]["lr"]=lr
            opt.step();opt.zero_grad(set_to_none=True);step+=1
            if step==1 or step%16==0:
                log(out/"metrics.jsonl",event="update",step=step,lr=lr,phase=phase,active_fm=0,active_terminal=max(0,step-PROPOSAL_STEPS),seconds_session=time.monotonic()-start,**{k:v.item() for k,v in totals.items()})
            totals={}
            if step%2500==0:
                stats=evaluate(net,val,manifest["dev"],4,config["track_keyed_eval_noise_scale"],torch.device("cuda"))
                atomic(out/f"dev-{step}.pt",lambda f:torch.save(stats,f))
                score=stats["metrics"]["minFDE"]
                if score<best:
                    best=score;save(out/"best.pt")
                log(out/"metrics.jsonl",event="validation",step=step,**stats["metrics"],actor_oracle=stats["coverage"][:,0].mean().item(),joint_minus_actor=stats["coverage"][:,1].mean().item(),duplicate_rate=stats["coverage"][:,2].mean().item())
                training_mode(net,arm)
            if step%64==0 or step%2500==0 or step==1: save(latest)
    save_json(done,dict(step=step,best_dev_minFDE=best,config_hash=cfg_id,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    run(sys.argv[1])
    import summary

