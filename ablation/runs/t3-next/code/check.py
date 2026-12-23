import torch
from av2_data import Scenarios, collate
import architecture, continuation
from train import move
from experiment import load
from scale_experiment import evaluate
from pathlib import Path

train=Scenarios("data/av2/train.tar",limit=4,structured_map=True)
val=Scenarios("data/av2/val.tar",limit=4,structured_map=True,return_ids=True)
scene,y,valid=move(collate([train[i] for i in range(4)]),"cuda")
baseline=None
for group in (architecture,continuation):
    for arm in group.ARMS:
        net=group.setup(arm).eval()
        rng=torch.Generator(device="cuda").manual_seed(192)
        with torch.no_grad():
            zero=torch.zeros_like(net.encode(scene)[0])
            xy,prob=net(scene,zero)
            assert torch.isfinite(xy).all() and torch.isfinite(prob).all()
            if arm=="A00": baseline=xy
            if arm=="A10": torch.testing.assert_close(xy,baseline,atol=.0002,rtol=.00001)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            losses=net.loss(scene,y,valid,"joint",rng,.2,1.)
        losses["loss"].backward()
        assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
        if arm in ("C5","A10","A11"):
            g=[m.head_gate.weight.grad for m in net.modules() if hasattr(m,"head_gate")]
            assert any(t is not None and t.abs().max()>0 for t in g)
        if arm=="A11":
            att=[m for m in net.modules() if isinstance(m,architecture.Attention)]
            for m in att: m.capture_logits=True
            result=evaluate(net,val,range(4),4,0.,torch.device("cuda"))
            assert result["coverage"].shape==(4,4)
            assert all(hasattr(m,"logit_stats") for m in att)
        print(arm, net.variant, sum(p.numel() for p in net.parameters()),float(losses["loss"]),flush=True)
