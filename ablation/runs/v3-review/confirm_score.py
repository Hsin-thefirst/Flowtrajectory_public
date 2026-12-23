from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from av2_data import Scenarios
from experiment import atomic, collate_ids, load, save_json
from model import world_errors
from model_v2 import StructuredFlow
from train import move

out=Path("runs/v3-review")
if (out/"S2-confirm.json").exists():
    raise SystemExit("S2 confirmation already saved")
parent=Path("runs/scaling-v2/formal-base-refiner-19")
base=load(parent/"best.pt")
best=load(Path("runs/v3-screen/S2/best.pt"))
saved=load(parent/"full.pt")
manifest=load(Path("runs/terminal-v1/baseline.pt"))
prior=load(Path("runs/v3-screen/D2-train.pt"))
prior_world=int(torch.stack([x[3] for x in prior]).argmin(1).bincount(minlength=6).argmax())
del prior
dev=set(manifest["dev"])
indices=[i for i in saved["indices"] if i not in dev]
val=Scenarios("data/av2/val.tar",structured_map=True,return_ids=True)
assert val.scene_ids==manifest["scenes"] and len(indices)==20823
net=StructuredFlow("base","refiner")
net.load_state_dict(base["model"])
net.cuda().eval()
probe=StructuredFlow("base","refiner")
head=torch.nn.ModuleList((probe.score_actor,probe.score))
head.load_state_dict(best["head"])
head.cuda().eval()
del probe
scores=[]
features=[]
hook=net.score_actor.register_forward_pre_hook(lambda _module,args: features.append(args[0]))
with torch.inference_mode():
    loader=DataLoader(Subset(val,indices),batch_size=4,num_workers=4,collate_fn=collate_ids)
    for raw,_ in loader:
        scene,y,valid=move(raw,"cuda")
        enc=net.encode(scene)
        pred=net.rollout(enc,torch.zeros_like(enc[0]),scene["lanes"])
        scored=scene["scored"]
        prob=net.logits(pred,enc[2],enc[1],scored).softmax(1)

        token=head[0](features.pop().half().float())
        pooled=(token*scored[:,None,:,None]).sum(2)/scored.sum(1)[:,None,None]
        logits=head[1](torch.cat((pooled,pooled-pooled.mean(1,keepdim=True)),dim=-1)).squeeze(-1)
        _,fde=world_errors(pred*10,y,scored[...,None]&valid)
        row=torch.arange(len(y),device="cuda")
        scores.append(torch.stack((fde.amin(1), fde[row,prob.argmax(1)], fde[row,logits.argmin(1)], fde[:,prior_world]),dim=1).cpu())
hook.remove()
x=torch.cat(scores).double().numpy()
assert np.isfinite(x).all()
reference=saved["values"][indices][:,[0,4]].double().numpy()
assert np.abs(reference-x[:,:2]).mean(0).max()<.002
rng=np.random.default_rng(19)
delta=x[:,1]-x[:,2]
ci=np.percentile([rng.choice(delta,len(delta)).mean() for _ in range(1000)],[2.5,97.5])
atomic(out/"S2-confirm.pt",lambda f:torch.save(dict(indices=indices,values=torch.from_numpy(x)),f))
result=dict(n=len(x),selected_step=best["step"],geometry_minFDE=x[:,0].mean(),top1_v2=x[:,1].mean(),top1_S2=x[:,2].mean(),
            top1_train_winner_prior=x[:,3].mean(),improvement=delta.mean(),paired_ci95=ci.tolist())
save_json(out/"S2-confirm.json",result)
print(result,flush=True)
