import json
import os
import time

import numpy as np
import torch

from av2_data import collate


def move(batch, device):
    scene, target, mask = batch
    return ({k: v.to(device, non_blocking=True) for k, v in scene.items()},
            target.to(device, non_blocking=True), mask.to(device, non_blocking=True))


def world_errors(xy, target, valid):
    error = (xy - target[:, None]).norm(dim=-1)
    actor = valid.any(-1)[:, None]
    count = actor.sum(-1).clamp_min(1)
    ade = (error * valid[:, None]).sum(-1) / valid.sum(-1)[:, None].clamp_min(1)
    last = (valid * torch.arange(valid.size(-1), device=valid.device)).amax(-1)
    end = error.gather(-1, last[:, None, :, None].expand(-1, xy.size(1), -1, 1)).squeeze(-1)
    return (ade * actor).sum(-1) / count, (end * actor).sum(-1) / count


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
