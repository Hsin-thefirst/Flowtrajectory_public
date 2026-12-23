import json, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from scale_experiment import build, evaluate
from experiment import load, save_json, atomic, collate_ids, join_rows
from av2_data import Scenarios
from model import world_errors
from train import move

root=Path("runs/t3-screen")
parent=Path("runs/scaling-t2/formal-base-refiner-19")
state=load(parent/"best.pt")
manifest=load(Path("runs/terminal-v1/baseline.pt"))
device=torch.device("cuda")
net=build("base","refiner",19,device).eval()
net.load_state_dict(state["model"])
val=Scenarios("data/av2/val.tar",structured_map=True,return_ids=True)
assert val.scene_ids==manifest["scenes"]
reference=load(parent/"full.pt")
repro=evaluate(net,val,range(len(val)),4,0.,device)
delta=(repro["values"]-reference["values"]).abs()
assert delta.mean(0).max()<0.002, delta.mean(0)
audit=dict(parent_epoch=state["epoch"],parent_step=state["step"],config=state["config"],schedule=state["schedule"],scale=net.residual_scale.tolist(),refresh=getattr(net,"refresh_map",False),refresh_consumer_calls=[],full=repro["metrics"],mean_abs_reproduction_delta=delta.mean(0).tolist(),t2_fm_updates=0,t2_terminal_updates=124960-15620)
save_json(root/"D0.json",audit)
train=Scenarios("data/av2/train.tar",structured_map=True,return_ids=True)
assert len(train)==199908 and set(train.scene_ids).isdisjoint(val.scene_ids)
atomic(root/"training-scene-order.pt",lambda f:torch.save(train.scene_ids,f))
ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(619))[:4165].tolist()
with torch.inference_mode():
    for name,ds,indices in [("train",train,ids),("dev",val,manifest["dev"])]:
        cache=[]; lengths=[]; counts=[]; rows=[]; durations=[]
        for raw,keys in DataLoader(Subset(ds,indices),batch_size=4,collate_fn=collate_ids,num_workers=4):
            scene,y,valid=move(raw,device)
            start=time.perf_counter()
            enc=net.encode(scene)
            pred=net.rollout(enc,torch.zeros_like(enc[0]),scene["lanes"])
            features=[]
            hook=net.score_actor.register_forward_pre_hook(lambda m,args:features.append(args[0].detach()))
            prob=net.logits(pred,enc[2],enc[1],scene["scored"]).softmax(-1)
            hook.remove()
            torch.cuda.synchronize()
            durations.append(1000*(time.perf_counter()-start))
            pred=pred*10
            mask=scene["scored"][:,:,None]&valid
            assert mask.any(-1).eq(scene["scored"]).all() and mask[scene["scored"]].all()
            ade,fde=world_errors(pred,y,mask)
            end=(pred[:,:,:,-1]-y[:,None,:,-1]).norm(dim=-1)
            actor_oracle=(end.min(1).values*scene["scored"]).sum(1)/scene["scored"].sum(1)
            seg=scene["lanes"]; lengths.extend((seg[...,2:]-seg[...,:2]).norm(dim=-1)[scene["lane_valid"]].tolist())
            for i,(key,_) in enumerate(keys):
                scored=scene["scored"][i]; feat=features[0][i,:,scored].cpu().half()
                cache.append((key,feat,ade[i].cpu(),fde[i].cpu(),prob[i].cpu()))
                ends=pred[i,:,scored,-1]
                dup=torch.pdist(ends.flatten(1)).div(scored.sum().sqrt()).min()<.25
                costs=fde[i].sort().values
                counts.append([int(scored.sum()),int(enc[3][i].sum()-scored.sum())])
                rows.append([float(costs[0]),float(actor_oracle[i]),float(costs[1]-costs[0]<.1),float(dup)])
        atomic(root/f"D2-{name}.pt",lambda f:torch.save(cache,f))
        stat=torch.tensor(rows).mean(0); freq=torch.stack([c[3] for c in cache]).argmin(-1).bincount(minlength=6).float()/len(cache)
        if name=="train": prior=freq
        p=torch.stack([c[4] for c in cache]); err=torch.stack([c[3] for c in cache])
        result=dict(shared_fde=float(stat[0]),actor_oracle=float(stat[1]),near_ties_0p1m=float(stat[2]),duplicate_endpoint_rms_0p25m=float(stat[3]),winner_frequency=freq.tolist(),mean_scored_context=torch.tensor(counts).float().mean(0).tolist(),map_segment_m=torch.tensor(lengths).quantile(torch.tensor([.5,.95,.99])).tolist(),batch4_latency_ms=torch.tensor(durations).quantile(torch.tensor([.5,.95])).tolist(),uniform_random_expected_top1=err.mean().item(),prior_top1=err[:,prior.argmax()].mean().item(),current_top1=err.gather(1,p.argmax(1,keepdim=True)).mean().item())
        save_json(root/f"D1-D2-{name}.json",result)
        print(name,result,flush=True)
