import sys
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from experiment import load,atomic,log,save_json
from model_v2 import StructuredFlow

root=Path("runs/v3-screen")
arm=sys.argv[1]; assert arm in ("S0","S1","S2")
out=root/arm;out.mkdir(exist_ok=True)
if (out/"result.json").exists(): sys.exit()
train=load(root/"D2-train.pt");dev=load(root/"D2-dev.pt")
assert not {v[0] for v in train}.intersection(v[0] for v in dev)
torch.manual_seed(19);net=StructuredFlow("base","refiner")
head=torch.nn.ModuleList([net.score_actor,net.score]).cuda()
del net
opt=torch.optim.AdamW(head.parameters(),lr=1e-4)
rng=torch.Generator().manual_seed(1919)
def predict(batch):

    features=pad_sequence([row[1].transpose(0,1) for row in batch],batch_first=True).transpose(1,2).cuda().float()
    n=torch.tensor([row[1].size(1) for row in batch],device="cuda")
    valid=torch.arange(features.size(2),device="cuda")[None,:]<n[:,None]
    pooled=(head[0](features)*valid[:,None,:,None]).sum(2)/n[:,None,None]
    output=head[1](torch.cat((pooled,pooled-pooled.mean(1,keepdim=True)),-1)).squeeze(-1)
    return output,torch.stack([row[3] for row in batch]).cuda()
@torch.no_grad()
def evaluate():
    rows=[]
    for i in range(0,len(dev),64):
        batch=dev[i:i+64];pred,err=predict(batch)
        if arm=="S2":
            idx=pred.argmin(1);prob=torch.stack([row[4] for row in batch]).cuda()
        else:
            prob=pred.softmax(1);idx=prob.argmax(1)
        win=err.argmin(1);ar=torch.arange(len(batch),device="cuda")
        p=prob[ar,win].clamp_min(1e-8); best=err[ar,win]
        top=err[ar,idx]; conf,choice=prob.max(1)
        ade=torch.stack([row[2] for row in batch]).min(1).values.cuda()
        rows.append(torch.stack((best,ade,top,best+(1-p).square(),-p.log(),-(prob*prob.clamp_min(1e-8).log()).sum(1),conf,(choice==win).float(),(top-best<=.1).float()),1).cpu())
    x=torch.cat(rows)
    bins=[]
    for i in range(10):
        mask=(x[:,6]>=i/10)&((x[:,6]<(i+1)/10) if i<9 else (x[:,6]<=1))
        if mask.any():bins.append([int(mask.sum()),*x[mask,6:8].mean(0).tolist()])
    keys=("minFDE","minADE","top1_FDE","Brier","NLL","entropy","mean_confidence","winner_accuracy","within_10cm")
    return x,dict(zip(keys,x.mean(0).tolist()),reliability=bins)
latest=out/"latest.pt";step=0;best=float("inf")
if latest.exists():
    ck=load(latest);head.load_state_dict(ck["head"]);opt.load_state_dict(ck["optimizer"]);rng.set_state(ck["rng"]);step,best=ck["step"],ck["best"]
while step<5000:
    pred,err=predict([train[i] for i in torch.randint(len(train),(64,),generator=rng).tolist()])
    if arm=="S0": loss=torch.nn.functional.cross_entropy(pred,err.argmin(1))
    elif arm=="S1":loss=(-( -err/.5).softmax(1)*pred.log_softmax(1)).sum(1).mean()
    else:loss=(pred-err).square().mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step();step+=1
    if step%50==0:log(out/"metrics.jsonl",step=step,loss=float(loss))
    if step%250==0:
        x,m=evaluate()
        log(out/"metrics.jsonl",step=step,event="dev",**m)
        if m["top1_FDE"]<best:
            best=m["top1_FDE"]
            atomic(out/"best.pt",lambda f:torch.save(dict(head=head.state_dict(),step=step,metrics=m,rows=x),f))
        atomic(latest,lambda f:torch.save(dict(head=head.state_dict(),step=step,best=best,optimizer=opt.state_dict(),rng=rng.get_state()),f))
save_json(out/"result.json",dict(arm=arm,updates=step,best_dev_top1=best,train_scenes=len(train),dev_scenes=len(dev),temperature_m=.5 if arm=="S1" else None))
