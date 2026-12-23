import torch
from architecture import setup
from av2_data import Scenarios,collate
from train import move

data=Scenarios("data/av2/train.tar",limit=4,structured_map=True)
scene,y,valid=move(collate([data[i] for i in range(4)]),"cuda")
for arm,seed in (("A01G1",19),("A00",42),("G1",73)):
    net=setup(arm,seed)
    rng=torch.Generator(device="cuda").manual_seed(123)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        losses=net.loss(scene,y,valid,"joint",rng,.2,1.)
    losses["loss"].backward()
    assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
    print(arm,seed,float(losses["loss"]),sum(v.numel() for v in net.parameters()),flush=True)
assert divmod(199908,64)==(3123,36) and 3124*40==124960
