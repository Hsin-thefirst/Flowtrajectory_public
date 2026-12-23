import torch
from screen import ARMS,setup,training_mode
from train import move
from av2_data import Scenarios,collate
from model import world_errors
from experiment import save_json
from pathlib import Path

data=Scenarios("data/av2/train.tar",limit=4,structured_map=True)
scene,y,valid=move(collate([data[i] for i in range(4)]),"cuda")
reports={}
for arm in ARMS:
    net=setup(arm)
    training_mode(net,arm)
    rng=torch.Generator(device="cuda").manual_seed(192)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss=net.loss(scene,y,valid,"joint",rng,.03,1.)
    loss["loss"].backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert grad>0 and all(p.grad is None for p in net.parameters() if not p.requires_grad)
    net.eval()
    with torch.no_grad():
        noise=torch.randn_like(net.encode(scene)[0]);xy,p=net(scene,noise)
        assert torch.isfinite(xy).all() and torch.isfinite(p).all()
        perm=torch.arange(y.shape[1]-1,-1,-1,device=y.device)
        actor_keys=("observed","history","actor_type","scored")
        s={k:(v[:,perm] if k in actor_keys else v) for k,v in scene.items()}
        yp,pp=net(s,noise[:,:,perm])
        assert torch.allclose(yp,xy[:,:,perm],atol=.005,rtol=.0002) and torch.allclose(pp,p,atol=.0002)
        s=dict(scene,lane_valid=torch.zeros_like(scene["lane_valid"]))
        assert torch.isfinite(net(s,noise)[0]).all()
        lane_keys=("lanes","lane_valid","map_geometry","lane_type")
        empty={k:(v[:,:0] if k in lane_keys else v) for k,v in scene.items()}
        assert torch.isfinite(net(empty,noise)[0]).all()
        single={k:v[:1] for k,v in scene.items()}
        n=int(single["observed"][0].any(-1).sum())
        trimmed={k:(v[:,:n] if k in actor_keys else v) for k,v in single.items()}
        assert torch.allclose(net(trimmed,noise[:1,:,:n])[0],xy[:1,:,:n],atol=.005,rtol=.0002)
        single_xyz=net(single,noise[:1])[0]
        assert torch.allclose(single_xyz,xy[:1],atol=.005,rtol=.0002)
        enc=net.encode(scene)
        coarse=net.curve(enc[0],enc[2],enc[1])
        assert torch.allclose(coarse[...,9::10,:],enc[0],atol=1e-5)
    reports[arm]=dict(gradient_norm=float(grad),fm=float(loss["flow"]),terminal=float(loss["terminal"]))
    print(arm,reports[arm],flush=True)
save_json(Path("runs/t3-screen/invariants.json"),reports)
