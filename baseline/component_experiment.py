
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import scale_experiment as scaling
from av2_data import Scenarios
from experiment import ROOT as E1, atomic, load, save_json
from model import world_errors
from model_t2 import Attention, Block, FutureBlock, StructuredFlow

CAPACITY = Path("runs/scaling-t2")
ROOT = Path("runs/components-t2")
GRID = np.arange(65, dtype=np.float32) * 4.0


def candidate_routes(lanes, origin, rot, scene):
    tracks = scene["history"]
    routes = np.zeros((len(tracks), 6, len(GRID), 2), np.float32)
    valid = np.zeros(len(tracks), bool)
    graph, lines, owners, indices = {}, {}, [], []
    allowed = {"VEHICLE", "BUS"}
    for lane in lanes.values():
        if lane["lane_type"] not in allowed or len(lane["centerline"]) < 2:
            continue
        key = lane["id"]
        points = np.array([(p["x"], p["y"]) for p in lane["centerline"]])
        lines[key] = (points - origin) @ rot
        graph[key] = sorted(lane["successors"])
        owners.extend([key] * (len(points) - 1))
        indices.extend(range(len(points) - 1))
    if not lines:
        return dict(route_grid=routes, route_valid=valid)
    starts = np.concatenate([line[:-1] for line in lines.values()])
    delta = np.concatenate([np.diff(line, axis=0) for line in lines.values()])
    lens = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(lens[:, None], 1e-6)
    for a in np.flatnonzero(np.isin(scene["actor_type"], [0, 4]) & scene["observed"][:, -1]):
        pos, velocity = tracks[a, -1, :2], tracks[a, -1, 2:4]
        speed = np.linalg.norm(velocity)
        if speed < 1:
            continue
        heading = velocity / speed
        along = np.clip(((pos - starts) * unit).sum(1), 0, lens)
        projected = starts + along[:, None] * unit
        distance = np.linalg.norm(pos - projected, axis=1)
        agreement = unit @ heading
        score = distance**2 + 9 * (1 - agreement)
        score[(agreement <= 0) | (lens < 1e-5)] = np.inf
        i = score.argmin()
        if not np.isfinite(score[i]) or distance[i] > 5:
            continue
        key = owners[i]
        initial = np.vstack([projected[i], lines[key][indices[i] + 1 :]])
        paths = [(initial, (key,), np.linalg.norm(np.diff(initial, axis=0), axis=1).sum())]

        for _ in range(20):
            expanded = []
            changed = False
            for line, visited, length in paths:
                successors = [x for x in graph[visited[-1]] if x in lines and x not in visited]
                if length >= max(30, 8 * speed) or not successors:
                    expanded.append((line, visited, length))
                    continue
                changed = True
                for next_id in successors:
                    segment = lines[next_id]
                    extended = np.vstack((line, segment))
                    extra = np.linalg.norm(np.diff(extended[len(line) - 1 :], axis=0), axis=1).sum()
                    expanded.append((extended, visited + (next_id,), length + extra))
            paths = expanded[:12]
            if not changed:
                break
        lateral = np.array([-heading[1], heading[0]])
        options = []
        for path, _, _ in paths:
            distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            keep = np.r_[True, np.diff(distances) > 1e-5]
            if keep.sum() < 2:
                continue
            sampled = np.stack([np.interp(GRID, distances[keep], path[keep, j]) for j in range(2)], axis=1)
            sampled -= sampled[0].copy()
            horizon = min(len(GRID) - 1, max(1, round(speed * 6 / 4)))
            options.append((sampled[horizon] @ lateral, sampled))
        if options:
            options.sort(key=lambda entry: entry[0])
            for k, idx in enumerate(np.linspace(0, len(options) - 1, 6).round().astype(int)):
                routes[a, k] = options[idx][1]
            valid[a] = True
    return dict(route_grid=routes, route_valid=valid)


class RouteProposal(StructuredFlow):
    def __init__(self, preset, variant):
        super().__init__(preset, variant)
        with torch.random.fork_rng(devices=[]):
            self.progress_gate = nn.Linear(self.world.size(-1), 7)
        nn.init.zeros_(self.progress_gate.weight)
        nn.init.zeros_(self.progress_gate.bias)

    def encode(self, scene):
        base, cond, start, active, mem, valid, bias = super().encode(scene)
        params = self.progress_gate(cond.mean(-2)).float()
        velocity = scene["history"][:, :, -1, 2:4]
        speed = velocity.norm(dim=-1)

        distance = (speed[:, None, :, None] * (2 * torch.sigmoid(params[..., :6]))).cumsum(-1)
        grid = (distance / 4).clamp(0, len(GRID) - 1)
        left = grid.long()
        right = (left + 1).clamp_max(len(GRID) - 1)
        points = scene["route_grid"].transpose(1, 2)

        def gather(i):
            return points.gather(-2, i[..., None].expand(-1, -1, -1, -1, 2))

        route = torch.lerp(gather(left), gather(right), (grid - left)[..., None])
        cv = velocity[:, None, :, None] * torch.arange(1, 7, device=base.device)[:, None]
        gate = params[..., 6:].sigmoid() * scene["route_valid"][:, None, :, None]
        base = base + gate[..., None] * (route - cv) / 10
        center = (scene["lanes"][..., :2] + scene["lanes"][..., 2:]) / 20
        bias = -0.5 * torch.cdist(base.flatten(1, 3).float(), center.float()).square()
        return base, cond, start, active, mem, valid, bias


class AdjustedAttention(Attention):
    def __init__(self, original, kind):

        nn.Module.__init__(self)
        self.heads = original.heads
        self.q, self.kv, self.out = original.q, original.kv, original.out
        dim = self.q.in_features
        self.qnorm = nn.RMSNorm(dim // self.heads) if kind == "qknorm" else nn.Identity()
        self.knorm = nn.RMSNorm(dim // self.heads) if kind == "qknorm" else nn.Identity()
        self.gate = nn.Linear(dim, self.heads) if kind == "headgate" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def memory(self, x):
        k, v = super().memory(x)
        return self.knorm(k), v

    def forward(self, q, memory, allowed=None, bias=None):
        query = self.qnorm(self.split(self.q(q)))
        mask = None if allowed is None else allowed[:, None, None, :]
        if bias is not None:
            mask = bias[:, None].to(query.dtype).masked_fill(~mask, float("-inf"))
        k, v = memory
        out = F.scaled_dot_product_attention(query, k.to(query.dtype), v.to(query.dtype), attn_mask=mask)
        if self.gate is not None:
            out = out * self.gate(q).sigmoid().transpose(1, 2)[..., None]
        return self.out(out.transpose(1, 2).flatten(-2))


class SwiGLU(nn.Module):
    def __init__(self, ff):
        super().__init__()
        width = ff[0].in_features
        hidden = ff[0].out_features * 2 // 3
        self.expand = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)
        self.dropout = ff[2] if isinstance(ff[2], nn.Dropout) else nn.Identity()

    def forward(self, x):
        value, gate = self.expand(x).chunk(2, -1)
        return self.down(self.dropout(value * F.silu(gate)))


def component_model(preset, variant, kind):
    if kind == "route":
        return RouteProposal(preset, variant)
    net = StructuredFlow(preset, variant)
    if kind == "refresh":
        net.refresh_map = True
        return net
    with torch.random.fork_rng(devices=[]):
        adjust_blocks(net, kind)
    return net


def adjust_blocks(net, kind):
    for parent in list(net.modules()):
        if kind == "swiglu" and isinstance(parent, (Block, FutureBlock)):
            parent.ff = SwiGLU(parent.ff)
        if kind in ("headgate", "qknorm"):
            for name, child in list(parent.named_children()):
                if isinstance(child, Attention):
                    setattr(parent, name, AdjustedAttention(child, kind))


class FixedRanking(StructuredFlow):
    def __init__(self, preset, variant, kind, noise_scale):
        super().__init__(preset, variant)
        self.kind = kind
        self.noise_scale = noise_scale
        self.requires_grad_(False)
        self.score.requires_grad_(True)
        self.score_actor.requires_grad_(True)

    def loss(self, scene, future, valid, phase, rollout_rng, temperature, terminal_weight):
        self.eval()
        with torch.no_grad():
            encoded = self.encode(scene)
            base, cond, start = encoded[:3]
            eps = torch.randn(base.shape, device=base.device, generator=rollout_rng) * self.noise_scale
            xy = self.rollout(encoded, eps, scene["lanes"])
            mask = valid & scene["scored"][..., None]
            _, end = world_errors(xy, future.masked_fill(~mask[..., None], 0.0) / 10, mask)
            label = end.argmin(1) if self.kind == "rank-hard" else (-end / 0.1).softmax(1)
        scores = self.logits(xy, start, cond, scene["scored"])
        ce = F.cross_entropy(scores.float(), label)
        return dict(loss=ce, score=ce, terminal=end.min(1).values.mean())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "complete.json").exists():
        return
    capacity = json.loads((CAPACITY / "complete.json").read_text())
    formal = capacity["formal"]
    variants = defaultdict(list)
    for run in formal:
        variants[run["config"]["variant"]].append(run)
    variant = min(variants, key=lambda v: statistics.mean(x["best_dev_minFDE"] for x in variants[v]))
    reference = next(r for r in formal if r["config"]["seed"] == 19 and r["config"]["variant"] == variant)
    preset = reference["config"]["preset"]
    baseline = next(
        r
        for r in capacity["screening"]
        if r["config"]["seed"] == 19
        and r["config"]["variant"] == variant
        and r["config"]["preset"] == preset
    )

    formal_folder = CAPACITY / f"formal-{preset}-{variant}-19"
    best_epoch = load(formal_folder / "best.pt")["epoch"]
    diag = load(formal_folder / f"dev-{best_epoch:02d}.pt")
    components = ["route"] if diag["turn_count"] and diag["turn_outside"] > 0 else []
    if variant != "direct":
        components.append("refresh")
    components += ["swiglu", "qknorm", "headgate"]
    train = Scenarios("data/av2/train.tar", structured_map=True)
    val = Scenarios("data/av2/val.tar", structured_map=True, return_ids=True)
    manifest = load(E1 / "baseline.pt")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    profile = json.loads((CAPACITY / "profile.json").read_text())
    results = []

    def run_component(kind, seed):
        name = preset + "-" + kind

        def build(experiment_preset, variant, seed, device):
            torch.manual_seed(seed)
            if kind.startswith("rank-"):
                model = FixedRanking(preset, variant, kind, baseline["config"]["noise"])
                model.load_state_dict(load(formal_folder / "best.pt")["model"])
            else:
                model = component_model(preset, variant, kind)
                model.residual_scale.copy_(load(scaling.SOURCE)["model"]["residual_scale"])
            return model.to(device)

        builder = candidate_routes if kind == "route" else None
        train.route_builder = val.route_builder = builder
        r = scaling.train_run(
            train,
            val,
            manifest,
            name,
            variant,
            seed,
            "screen",
            profile["micro"],
            1,
            baseline["config"]["noise"],
            device,
            root=ROOT,
            model_builder=build,
        )
        folder = ROOT / f"screen-{name}-{variant}-{seed}"
        return r, folder, build

    base_dev = load(CAPACITY / f"screen-{preset}-{variant}-19" / "dev-01.pt")
    for kind in components:
        r, folder, _ = run_component(kind, 19)
        candidate = load(folder / "dev-01.pt")
        diff = candidate["values"][:, 0].double() - base_dev["values"][:, 0].double()
        half = 1.96 * diff.std().item() / len(diff) ** 0.5
        results.append(
            dict(
                component=kind,
                result=r,
                delta_minFDE=diff.mean().item(),
                paired_ci95_half=half,
                delta_turn_outside=r["turn_outside"] - baseline["turn_outside"],
            )
        )
        save_json(ROOT / "screening.json", results)
    finalists = [
        r
        for r in results
        if r["delta_minFDE"] + r["paired_ci95_half"] < 0
        and (r["component"] != "route" or r["delta_turn_outside"] < 0)
    ]
    confirmation = []
    if finalists:
        kind = min(finalists, key=lambda r: r["delta_minFDE"])["component"]
        for seed in (19, 42, 73):
            _, folder, build = run_component(kind, seed)
            model = build(preset, variant, seed, device)
            model.load_state_dict(load(folder / "best.pt")["model"])

            for arm in ("component", "reference"):
                path = folder / f"full-{arm}.pt"
                if path.exists():
                    continue
                if arm == "reference":
                    model = scaling.build(preset, variant, seed, device)
                    val.route_builder = None
                    control = CAPACITY / f"screen-{preset}-{variant}-{seed}" / "best.pt"
                    model.load_state_dict(load(control)["model"])
                stats = scaling.evaluate(
                    model, val, range(len(val)), profile["micro"], baseline["config"]["noise"], device
                )
                atomic(path, lambda f: torch.save(stats, f))
            a = load(folder / "full-component.pt")["values"][:, 0].double()
            b = load(folder / "full-reference.pt")["values"][:, 0].double()
            diff = a - b
            confirmation.append(
                dict(
                    seed=seed,
                    component=kind,
                    full_delta=diff.mean().item(),
                    full_ci95_half=1.96 * diff.std().item() / len(diff) ** 0.5,
                    confirm_delta=diff[manifest["confirm"]].mean().item(),
                )
            )
            save_json(ROOT / "confirmation.json", confirmation)
    rank = []
    if diag["metrics"]["top1_FDE"] > diag["metrics"]["minFDE"]:
        for kind in ("rank-hard", "rank-soft"):
            r, folder, _ = run_component(kind, 19)
            rank.append(load(folder / "dev-01.pt")["values"])
        torch.testing.assert_close(rank[0][:, :4], rank[1][:, :4], atol=0, rtol=0)
        save_json(
            ROOT / "fixed-ranking.json",
            dict(
                dev_scenes=len(rank[0]),
                hard_top1=rank[0][:, 4].mean().item(),
                soft_top1=rank[1][:, 4].mean().item(),
                hard_brier=rank[0][:, 5].mean().item(),
                soft_brier=rank[1][:, 5].mean().item(),
            ),
        )
    save_json(
        ROOT / "complete.json",
        dict(matched_baseline=baseline, components=results, confirmation=confirmation),
    )


if __name__ == "__main__":
    main()
