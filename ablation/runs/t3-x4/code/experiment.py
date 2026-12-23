
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from av2_data import Scenarios, collate
from model import JointFlow, world_errors
from train import move

ROOT = Path("runs/terminal-v1")
SOURCE = Path("runs/full/best.pt")
SCALES = (0.0, 0.25, 0.5, 1.0)
SEEDS = (19, 42, 73)


def atomic(path, writer, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open(mode) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, obj):
    atomic(path, lambda f: json.dump(obj, f, indent=2, allow_nan=False), "w")


def log(path, **entry):
    entry = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry)
    line = json.dumps(entry, allow_nan=False)
    print(line, flush=True)
    with path.open("a+b") as f:

        end = f.tell()
        if end:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                pos = end
                while pos:
                    start = max(0, pos - 4096)
                    f.seek(start)
                    tail = f.read(pos - start)
                    newline = tail.rfind(b"\n")
                    pos = start
                    if newline >= 0:
                        pos += newline + 1
                        break
                f.seek(pos)
                partial = f.read()
                atomic(path.with_suffix(".partial"), lambda out: out.write(partial))
                f.truncate(pos)
        f.write((line + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def collate_ids(items):
    samples, ids = zip(*items)
    return collate(samples), ids


def keyed_noise(ids, shape, seed=321):

    import uuid

    out = np.zeros(shape, np.float32)
    for b, (scene, tracks) in enumerate(ids):
        scene_key = uuid.UUID(scene).int
        for a, track in enumerate(tracks):

            data = str(track).encode()
            track_key = int.from_bytes(b"\x01" + data, "big")
            rng = np.random.default_rng([seed, scene_key, track_key])
            out[b, :, a] = rng.standard_normal((shape[1], shape[3], 2), dtype=np.float32)
    return torch.from_numpy(out)


def join_rows(xy, probs, target, mask):
    ade, fde = world_errors(xy, target, mask)
    winner = fde.argmin(1)
    b = torch.arange(len(winner), device=winner.device)
    end = fde[b, winner]
    last = (mask * torch.arange(60, device=b.device)).amax(-1)
    actor_end = (xy[b, winner] - target).norm(dim=-1).gather(-1, last[..., None]).squeeze(-1)
    scored = mask.any(-1)
    miss = ((actor_end > 2.0) & scored).sum(1) / scored.sum(1)
    return torch.stack(
        [
            end,
            ade.min(1).values,
            ade[b, winner],
            miss,
            fde[b, probs.argmax(1)],
            end + (1 - probs[b, winner]).square(),
        ],
        1,
    ).cpu()


COLUMNS = ["minFDE", "minADE", "ADE_at_minFDE", "actorMR", "top1_FDE", "Brier_at_minFDE"]


@torch.inference_mode()
def baseline(val, device):
    manifest = ROOT / "baseline.pt"
    if manifest.exists():
        return load(manifest)
    net = JointFlow(96).to(device).eval()
    net.load_state_dict(load(SOURCE)["model"])
    rng = torch.Generator(device=device).manual_seed(321)
    values, counts = [], []
    for batch, ids in DataLoader(val, batch_size=32, collate_fn=collate_ids, num_workers=6):
        scene, target, valid = move(batch, device)
        shape = (len(ids), 6, target.size(1), 6, 2)
        noise = torch.randn(shape, generator=rng, device=device)
        mask = valid & scene["scored"][..., None]
        xy, p = net(scene, noise=noise)
        row = join_rows(xy, p, target, mask)
        xy, p = net(scene, noise=noise.zero_())
        values.append(torch.stack([row, join_rows(xy, p, target, mask)], 1))
        counts.extend(scene["scored"].sum(1).tolist())
    values = torch.cat(values)
    mean = values.double().mean(0)
    if (
        len(val) != 24988
        or abs(mean[0, 0].item() - 3.83929) > 0.001
        or abs(mean[1, 0].item() - 3.466) > 0.002
    ):
        raise RuntimeError(f"Legacy reproduction mismatch: {mean.tolist()}")

    dev, confirm = [], []
    groups = {}
    for idx, count in enumerate(counts):
        groups.setdefault(min(count, 8), []).append(idx)
    for group in groups.values():
        random.Random(6721 + counts[group[0]]).shuffle(group)
        n = round(len(group) / 6)
        dev.extend(group[:n])
        confirm.extend(group[n : 2 * n])
    result = dict(values=values, dev=sorted(dev), confirm=sorted(confirm), scenes=val.scene_ids)
    atomic(manifest, lambda f: torch.save(result, f))
    log(
        ROOT / "events.jsonl",
        event="legacy_baseline",
        scenes=len(val),
        means=mean.tolist(),
        dev=len(dev),
        confirmation=len(confirm),
    )
    return result


def train_arm(
    train, seed, terminal, device, out, steps=512, batch=32, interval=64, workers=6, stop_after=None
):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rollout = torch.Generator(device=device).manual_seed(10000 + seed)
    model = JointFlow(96).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    schedule = dict(steps=steps, lr=0.0001, temperature=0.03, clipping=1.0)
    config = dict(
        seed=seed,
        terminal=terminal,
        batch=batch,
        train_size=len(train),
        archive=str(train.path),
        archive_bytes=train.path.stat().st_size,
        source=str(SOURCE),
        width=96,
        steps_per_solve=4,
        device=device.type,
    )
    latest = out / "latest.pt"
    step = offset = 0
    seconds = 0.0
    if latest.exists():
        saved = load(latest)
        if saved["config"] != config or saved["schedule"] != schedule:
            raise ValueError(f"Incompatible experiment checkpoint in {out}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        step, offset, seconds = saved["step"], saved["offset"], saved["seconds"]
        torch.set_rng_state(saved["rng"])
        rollout.set_state(saved["rollout_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
    else:
        model.load_state_dict(load(SOURCE)["model"])
    if step == steps:
        if not (out / "final.pt").exists():
            atomic(out / "final.pt", lambda f: torch.save(saved, f))
        return model.eval()
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 81))
    if steps * batch > len(order):
        raise ValueError("Continuation expects one non-repeating training sample per visit")
    loader = DataLoader(
        train,
        sampler=order[offset : steps * batch].tolist(),
        batch_size=batch,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(900 + seed),
    )
    log(
        out / "metrics.jsonl",
        event="start_or_resume",
        step=step,
        offset=offset,
        schedule=schedule,
        **config,
    )
    clock = time.monotonic()
    model.train()
    for sample in loader:
        scene, target, valid = move(sample, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            losses = model.loss(
                scene, target, valid, temperature=0.03, terminal_weight=terminal, rollout_rng=rollout
            )
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        step += 1
        offset += len(target)
        if step == 1 or step % 16 == 0 or step == steps:
            log(
                out / "metrics.jsonl",
                event="train",
                step=step,
                offset=offset,
                seconds=seconds + time.monotonic() - clock,
                **{k: v.item() for k, v in losses.items()},
            )
        if step % interval == 0 or step == steps:
            state = dict(
                config=config,
                schedule=schedule,
                step=step,
                offset=offset,
                epoch=0,
                seconds=seconds + time.monotonic() - clock,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                rollout_rng=rollout.get_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            )
            atomic(latest, lambda f: torch.save(state, f))
            if step == steps:
                atomic(out / "final.pt", lambda f: torch.save(state, f))
            if stop_after == step:
                os.kill(os.getpid(), 9)
    return model.eval()


@torch.inference_mode()
def evaluate(val, net, device, out, indices, scales, name):
    path = out / (name + ".pt")
    if path.exists():
        return load(path)
    values = []
    loader = DataLoader(Subset(val, indices), batch_size=32, num_workers=6, collate_fn=collate_ids)
    for sample, ids in loader:
        scene, target, valid = move(sample, device)
        shape = (len(ids), 6, target.size(1), 6, 2)
        noise = keyed_noise(ids, shape).to(device)
        base, cond, start, active = net.encode(**scene)
        rows = []
        for scale in scales:
            knots = net.sample(base, cond, scene["scored"], 4, scale * noise)
            xy = net.curve(knots, start, cond)
            p = net.logits(xy, start, cond, scene["scored"]).softmax(-1)
            rows.append(join_rows(xy * 10, p, target, valid & scene["scored"][..., None]))
        values.append(torch.stack(rows, 1))
    result = dict(indices=list(indices), scales=list(scales), values=torch.cat(values), metrics=COLUMNS)
    atomic(path, lambda f: torch.save(result, f))
    return result


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "complete.json").exists():
        return
    device = torch.device("cuda")
    torch.set_num_threads(2)
    val = Scenarios("data/av2/val.tar", return_ids=True)
    reference = baseline(val, device)
    train = Scenarios("data/av2/train.tar")
    selected = {}
    summary = []
    for seed in SEEDS:
        for terminal in (0, 1):
            out = ROOT / f"seed-{seed}-terminal-{terminal}"
            net = train_arm(train, seed, terminal, device, out)
            if seed == SEEDS[0]:
                screening = evaluate(val, net, device, out, reference["dev"], SCALES, "dev")
                best = screening["values"][:, :, 0].double().mean(0).argmin().item()
                selected[terminal] = SCALES[best]
            scales = SCALES if seed == SEEDS[0] else [selected[terminal]]
            full = evaluate(val, net, device, out, range(len(val)), scales, "full")
            for i, scale in enumerate(scales):
                for split, idx in (
                    ("full", slice(None)),
                    ("confirm", reference["confirm"]),
                    ("dev", reference["dev"]),
                ):
                    values = full["values"][idx, i].double()
                    diff = values[:, 0] - reference["values"][idx, 1, 0]
                    row = dict(
                        seed=seed,
                        terminal=terminal,
                        scale=scale,
                        split=split,
                        n=len(values),
                        selected=(scale == selected[terminal]),
                        **dict(zip(COLUMNS, values.mean(0).tolist())),
                        delta_vs_zero=diff.mean().item(),
                        ci95_half=1.96 * diff.std().item() / math.sqrt(len(diff)),
                    )
                    summary.append(row)
            save_json(ROOT / "summary.json", summary)
            log(
                ROOT / "events.jsonl",
                event="arm_complete",
                seed=seed,
                terminal=terminal,
                selected_scale=selected[terminal],
            )
    from experiment_report import render

    render(ROOT)
    save_json(ROOT / "complete.json", dict(selected=selected, seeds=SEEDS, completed=time.time()))


if __name__ == "__main__":
    run()
