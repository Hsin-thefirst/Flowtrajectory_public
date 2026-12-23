import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from av2_data import Scenarios, collate
from experiment import atomic, load, log, save_json
from model_screen import StructuredFlow
from scale_experiment import evaluate
from train import move

ROOT=Path("runs/t3-screen")
ANCHOR=Path("runs/scaling-t2/formal-base-refiner-19/best.pt")
ARMS=("C0","C1","C2","R0","R2","F0","F1","F2")
HEADS=("field_embed","time","future_blocks","velocity")

def setup(arm):
    torch.manual_seed(19)
    residual=arm[0]!="C"
    flow=arm.startswith("F")
    net=StructuredFlow("base","flow" if flow else "refiner")
    state=load(ANCHOR)
    if residual:
        head={k:v for k,v in net.state_dict().items() if k.split(".")[0] in HEADS}
        state["model"].update(head)
    net.load_state_dict(state["model"])
    net.scored_context=arm in ("R2","F1","F2")
    net.ade_weight=.1 if arm=="C1" else 0.
    net.direct_velocity=arm=="F2"
    if arm=="C2":
        net.chunk_meta=torch.nn.Linear(2,192)
        torch.nn.init.zeros_(net.chunk_meta.weight)
        torch.nn.init.zeros_(net.chunk_meta.bias)
    for k,p in net.named_parameters():
        p.requires_grad_(not residual or k.split(".")[0] in HEADS)
    net=net.cuda()
    net.fm_rng=torch.Generator(device="cuda").manual_seed(191)
    torch.manual_seed(193)
    return net

def training_mode(net,arm):
    net.train(arm[0]=="C")
    if arm[0]!="C":
        for key in HEADS: getattr(net,key).train()

def run(arm):
    assert arm in ARMS
    out=ROOT/arm
    out.mkdir(exist_ok=True)
    done=out/"result.json"
    if done.exists(): return
    net=setup(arm)
    terminal_rng=torch.Generator(device="cuda").manual_seed(192)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    limit=5000 if arm.startswith("C") else 10000
    sources=sorted((ROOT/"code").glob("*.py"))
    config=dict(arm=arm,anchor=str(ANCHOR),parent_epoch=39,seed=19,updates=limit,
                source_revision=hashlib.sha256(b"".join(p.read_bytes() for p in sources if p.name not in ("audit.py","score.py"))).hexdigest(),
                learning_rate=1e-4,optimizer="fresh AdamW",batch=64,micro=4,temperature=.03,
                track_keyed_eval_noise_scale=float(arm.startswith("F")),terminal_active_from=1,
                fm_active=arm.startswith("F"),scored_dynamic_context=net.scored_context,
                direct_velocity=net.direct_velocity,final_ade_weight=net.ade_weight,refresh=False,
                tagged_history=arm=="C2",trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                total=sum(p.numel() for p in net.parameters()),nfe=4)
    cfg_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save_json(out/"config.json",dict(config,config_hash=cfg_id))
    train=Scenarios("data/av2/train.tar",structured_map=True)
    assert train.scene_ids==load(ROOT/"training-scene-order.pt")
    val=Scenarios("data/av2/val.tar",structured_map=True,return_ids=True)
    manifest=load(Path("runs/terminal-v1/baseline.pt"))
    assert val.scene_ids==manifest["scenes"]
    groups=len(train)//64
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
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(10019+epoch))
        order=order[offset*64:min(groups,offset+limit-step)*64].tolist()
        loader=DataLoader(train,sampler=order,batch_size=4,num_workers=4,pin_memory=True,collate_fn=collate,
                          generator=torch.Generator().manual_seed(119+epoch))
        training_mode(net,arm)
        totals={}
        for i,raw in enumerate(loader,1):
            scene,target,mask=move(raw,torch.device("cuda"))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=net.loss(scene,target,mask,"joint",terminal_rng,.03,1.)
            (loss["loss"]/16).backward()
            for key,t in loss.items(): totals[key]=totals.get(key,0.)+t.detach()/16
            if i%16: continue
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if step==0:
                assert float(norm)>0 and (not config["fm_active"] or totals["flow"].item()>0)
            opt.step();opt.zero_grad(set_to_none=True);step+=1
            if step==1 or step%16==0:
                log(out/"metrics.jsonl",event="update",step=step,active_fm=step*config["fm_active"],active_terminal=step,seconds_session=time.monotonic()-start,**{k:v.item() for k,v in totals.items()})
            totals={}
            if step%1000==0:
                stats=evaluate(net,val,manifest["dev"],4,config["track_keyed_eval_noise_scale"],torch.device("cuda"))
                atomic(out/f"dev-{step}.pt",lambda f:torch.save(stats,f))
                score=stats["metrics"]["minFDE"]
                if score<best:
                    best=score;save(out/"best.pt")
                log(out/"metrics.jsonl",event="validation",step=step,**stats["metrics"])
                training_mode(net,arm)
            if step%64==0 or step%1000==0 or step==1: save(latest)
    save_json(done,dict(step=step,best_dev_minFDE=best,config_hash=cfg_id,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    run(sys.argv[1])
    import decision
