import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from architecture import ROOT, run, setup
from av2_data import Scenarios, collate
from experiment import collate_ids, load, save_json
from model import world_errors
from scale_experiment import evaluate
from train import move


def freeze_parent():
    formal = Path("runs/v3-confirm")
    assert (formal / "formal-summary.md").is_file()
    candidate = json.loads((formal / "selection.json").read_text())["selection"]
    dev = set(load(Path("runs/terminal-v1/baseline.pt"))["dev"])
    gains, misses = [], []
    for seed in (19, 42, 73):
        control = load(formal / f"control-{seed}/full.pt")
        trial = load(formal / f"candidate-{seed}/full.pt")
        assert control["indices"] == trial["indices"]
        keep = [i for i, index in enumerate(control["indices"]) if index not in dev]
        assert len(keep) == 20823
        delta = (control["values"][keep] - trial["values"][keep]).double().mean(0)
        gains.append(float(delta[0]))
        misses.append(float(-100 * delta[3]))
    chosen = candidate if np.mean(gains) >= .03 and min(gains) > 0 and max(misses) <= .5 else "A00"
    save_json(ROOT / "parent.json", dict(arm=chosen, screened_candidate=candidate,
              gains_m=gains, actor_miss_regression_pp=misses,
              rule="Candidate if mean gain >= 0.03 m, positive in all three seeds, and each ActorMR regression <= 0.5 pp; otherwise A00."))


def smoke(arm):
    train = Scenarios("data/av2/train.tar", limit=4, structured_map=True)
    scene, target, valid = move(collate([train[i] for i in range(4)]), "cuda")
    control = setup(arm, 19)
    loop = setup(arm, 19, True)
    state = control.state_dict()
    assert all(torch.equal(state[name], value) for name, value in loop.state_dict().items())
    count = []
    hooks = [block.register_forward_hook(lambda *args: count.append(1)) for block in loop.scene_blocks]
    rng = torch.Generator(device="cuda").manual_seed(192)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loop.loss(scene, target, valid, "joint", rng, .2, 1.)["loss"]
    loss.backward()
    assert len(count) == 4
    for hook in hooks:
        hook.remove()
    for block in loop.scene_blocks:
        grad = block.self_attn.q.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0


@torch.inference_mode()
def report(arm):
    val = Scenarios("data/av2/val.tar", structured_map=True, return_ids=True)
    manifest = load(Path("runs/terminal-v1/baseline.pt"))
    indices = manifest["dev"]
    assert val.scene_ids == manifest["scenes"]
    models, results, values = {}, {}, {}
    for name in ("control", "loop"):
        net = setup(arm, 19, name == "loop").eval()
        chk = load(ROOT / name / "best.pt")
        net.load_state_dict(chk["model"])
        stats = evaluate(net, val, indices, 4, 0., torch.device("cuda"))
        assert stats["indices"] == list(indices)
        values[name] = stats["values"].double().numpy()
        run_stats = json.loads((ROOT / name / "result.json").read_text())
        results[name] = dict(metrics=stats["metrics"], p50_ms=stats["latency_ms_p50"],
                             p95_ms=stats["latency_ms_p95"], checkpoint_step=chk["step"],
                             train_peak_bytes=run_stats["peak_gpu_bytes"],
                             last_training_session_seconds=run_stats["train_seconds"],
                             parameters=sum(p.numel() for p in net.parameters()))
        models[name] = net

    loader = DataLoader(Subset(val, indices), batch_size=4, num_workers=4,
                        collate_fn=collate_ids)
    updates = {name: [] for name in models}
    proposal = {name: [] for name in models}
    nearby = []
    for raw, _ in loader:
        scene, target, valid = move(raw, "cuda")
        seen = scene["observed"][..., -1]
        distances = torch.cdist(scene["history"][..., -1, :2], scene["history"][..., -1, :2])
        self_pair = torch.eye(seen.size(1), dtype=torch.bool, device="cuda")
        pairs = scene["scored"][:, :, None] & seen[:, :, None] & seen[:, None, :] & ~self_pair
        nearby.extend(((distances <= 10) & pairs).flatten(1).any(1).tolist())
        for name, net in models.items():
            net.track_scene_updates = True
            base, cond, start, *_ = net.encode(scene)
            updates[name].append(torch.stack(net.scene_updates).tolist())
            coarse = 10 * net.curve(base, start, cond)
            _, error = world_errors(coarse, target, valid & scene["scored"][..., None])
            proposal[name].extend(error.amin(1).tolist())
    delta = values["control"] - values["loop"]
    improvement = delta[:, 0]
    rng = np.random.default_rng(19)
    lo, hi = np.percentile([rng.choice(improvement, len(improvement)).mean()
                            for _ in range(2000)], [2.5, 97.5])
    miss_regression = -100 * delta[:, 3].mean()
    reduction = 1 - results["loop"]["parameters"] / results["control"]["parameters"]
    for name in models:
        results[name]["proposal_minFDE_m"] = float(np.mean(proposal[name]))
        results[name]["scene_block_relative_change"] = np.mean(updates[name], axis=0).tolist()
        results[name]["nearby_joint_minFDE_m"] = float(values[name][nearby, 0].mean())
    save_json(ROOT / "summary.json", dict(parent=arm, arms=results, gpu=torch.cuda.get_device_name(),
              dev_scenes=len(indices), nearby_scenes=sum(nearby), nearby_distance_m=10,
              minFDE_gain_m=float(improvement.mean()), paired_ci95_m=[float(lo), float(hi)],
              actor_miss_regression_pp=float(miss_regression), parameter_reduction=reduction,
              advance_geometry=bool(miss_regression <= .5 and improvement.mean() >= .03 and lo > 0),
              advance_compression=bool(miss_regression <= .5 and reduction >= .10 and lo >= -.02)))


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "prepare":
        freeze_parent()
    arm = json.loads((ROOT / "parent.json").read_text())["arm"]
    if task == "prepare":
        smoke(arm)
    elif task == "report":
        report(arm)
    else:
        assert task in ("control", "loop")
        run(arm, seed=19, tag=task, loop=task == "loop")

