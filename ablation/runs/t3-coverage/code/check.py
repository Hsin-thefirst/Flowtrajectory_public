import torch
from av2_data import Scenarios, collate
from coverage import ARMS, setup
from train import move

ds=Scenarios("data/av2/train.tar",limit=4,structured_map=True)
scene,y,valid=move(collate([ds[i] for i in range(4)]),"cuda")
ref=None
for arm in ARMS:
    net=setup(arm).eval()
    rng=torch.Generator(device="cuda").manual_seed(192)
    with torch.no_grad():
        base=net.encode(scene)[0]
        xy,p=net(scene,torch.zeros_like(base))
        assert torch.isfinite(xy).all() and torch.isfinite(p).all()
        if ref is None: ref=xy
        else: assert torch.allclose(xy,ref,atol=1e-5,rtol=1e-6)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss=net.loss(scene,y,valid,"joint",rng,.2,1.)
    loss["loss"].backward()
    assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
    if arm[1]=="1":
        assert net.mode_attention.out.weight.grad.abs().max()>0

    if arm=="W00": reference=loss["loss"].item()
    elif arm[-1]=="1": assert loss["loss"].item()<=reference+1e-5
    print(arm,loss["loss"].item(),flush=True)
