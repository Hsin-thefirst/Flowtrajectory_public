
import gc
import json
import math
import statistics
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from av2_data import Scenarios, collate
from experiment import (
    COLUMNS,
    ROOT as E1,
    SOURCE,
    atomic,
    collate_ids,
    join_rows,
    keyed_noise,
    load,
    log,
    save_json,
)
from model import JointFlow, world_errors
from model_t2 import StructuredFlow
from train import move

ROOT = Path("runs/scaling-t2")
BATCH = 64
CHECKPOINT_INTERVAL = 32


def build(preset, variant, seed, device):
    torch.manual_seed(seed)
    model = JointFlow(int(preset)) if preset.isdigit() else StructuredFlow(preset, variant)
    model.residual_scale.copy_(load(SOURCE)["model"]["residual_scale"])
    return model.to(device)


def objective(net, batch, phase, rng, temperature, terminal):
    scene, target, valid = batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if isinstance(net, JointFlow):
            return net.loss(scene, target, valid, temperature, terminal_weight=terminal, rollout_rng=rng)
        return net.loss(scene, target, valid, phase, rng, temperature, terminal)


def run_profile(train, device):
    path = ROOT / "profile.json"
    if path.exists():
        return json.loads(path.read_text())

    cases = [train[i] for i in range(96)]
    crowded = sorted(cases, key=lambda case: len(case[0]["scored"]), reverse=True)
    rows = []
    available = torch.cuda.mem_get_info()[0]
    for micro in (2, 4):
        for kind, data in (("typical", cases), ("crowded", crowded)):
            net = build("base", "flow", 19, device)
            groups = {k: sum(p.numel() for p in v.parameters()) for k, v in net.named_children()}
            groups["direct_parameters"] = sum(p.numel() for p in net.parameters(recurse=False))
            opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
            batch = move(collate(data[:micro]), device)
            rng = torch.Generator(device=device).manual_seed(19)
            torch.cuda.reset_peak_memory_stats()
            try:
                for i in range(4):
                    opt.zero_grad(set_to_none=True)
                    if i == 1:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                    loss = objective(net, batch, "joint", rng, 0.1, 1)["loss"]
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                seconds = (time.perf_counter() - start) / 3
                peak = torch.cuda.max_memory_allocated()
                rows.append(
                    dict(
                        micro=micro,
                        kind=kind,
                        actors=batch[0]["scored"].size(1),
                        seconds=seconds,
                        peak_bytes=peak,
                        scenes_per_s=micro / seconds,
                        ok=True,
                    )
                )
                del loss
            except torch.OutOfMemoryError:
                rows.append(dict(micro=micro, kind=kind, ok=False))
            del net, opt, batch
            gc.collect()
            torch.cuda.empty_cache()
    choices = [
        m
        for m in (2, 4)
        if all(r["ok"] and r["peak_bytes"] < 0.78 * available for r in rows if r["micro"] == m)
    ]
    if not choices:
        raise RuntimeError(f"Microbatches 2 and 4 exceed the tested memory budget: {rows}")
    micro = max(choices, key=lambda m: min(r["scenes_per_s"] for r in rows if r["micro"] == m))
    stats = dict(
        device=torch.cuda.get_device_name(device),
        torch_version=str(torch.__version__),
        torch_cuda=torch.version.cuda,
        revision="workspace source snapshot in source.tar",
        micro=micro,
        accumulation=BATCH // micro,
        profiles=rows,
        base_parameters=groups,
        total_base_parameters=sum(groups.values()),
        starting_free_bytes=available,
    )
    save_json(path, stats)
    return stats


@torch.inference_mode()
def evaluate(net, val, indices, micro, scale, device):
    net.eval()
    structured = hasattr(net, "map_embed")
    parts = []
    latencies = []
    diagnostics = []
    coverage = []
    loader = DataLoader(
        Subset(val, indices),
        batch_size=micro,
        collate_fn=collate_ids,
        num_workers=4,
        generator=torch.Generator().manual_seed(771),
    )
    for sample, ids in loader:
        scene, target, valid = move(sample, device)
        shape = (len(ids), 6, target.size(1), 6, 2)
        noise = keyed_noise(ids, shape).to(device) * scale if scale else target.new_zeros(shape)
        if not structured:
            scene.pop("map_geometry", None)
        xy, prob = net(scene, noise=noise)
        mask = valid & scene["scored"][..., None]
        parts.append(join_rows(xy, prob, target, mask))
        labeled = mask.any(-1)
        last = (mask * torch.arange(mask.size(-1), device=device)).amax(-1)
        endpoint = xy.gather(3, last[:, None, :, None, None].expand(-1, xy.size(1), -1, 1, 2)).squeeze(3)
        truth_end = target.gather(2, last[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        error = (endpoint - truth_end[:, None]).norm(dim=-1)
        actor = (error.amin(1) * labeled).sum(1) / labeled.sum(1).clamp_min(1)
        shared = (error * labeled[:, None]).sum(2).amin(1) / labeled.sum(1).clamp_min(1)
        relative = endpoint[:, :, None] - endpoint[:, None, :]
        pair_dist = (relative.square().sum(-1) * labeled[:, None, None]).sum(-1)
        distinct = ~torch.eye(xy.size(1), dtype=torch.bool, device=device)
        duplicate = ((pair_dist / labeled.sum(1).clamp_min(1)[:, None, None] < .25**2) & distinct).flatten(1).any(1)
        coverage.append(torch.stack((actor, shared-actor, duplicate.float(), labeled.sum(1).float()),1).cpu())


        velocity = scene["history"][:, :, -1, 2:4]
        origin = scene["history"][:, :, -1, :2]
        speed = velocity.norm(dim=-1)
        unit = velocity / speed.clamp_min(1e-6)[..., None]
        target_d = target[:, :, -1] - origin
        lat_unit = torch.stack((-unit[..., 1], unit[..., 0]), -1)
        eligible = (scene["actor_type"] == 0) & mask.all(-1) & (speed >= 2) & (target_d.norm(dim=-1) > 5)
        turn = eligible & ((target_d * unit).sum(-1) < 0.70710678 * target_d.norm(dim=-1))
        lateral = (xy[:, :, :, -1] * lat_unit[:, None]).sum(-1)
        truth = (target[:, :, -1] * lat_unit).sum(-1)
        outside = (truth < lateral.amin(1)) | (truth > lateral.amax(1))
        _, fde = world_errors(xy, target, mask)
        winner = fde.argmin(1)
        end = xy[torch.arange(len(xy), device=device), winner, :, -1]
        longitudinal = ((end - target[:, :, -1]) * unit).sum(-1).abs()

        diagnostics.append(
            torch.stack(
                (turn.sum(1), (turn & outside).sum(1), (longitudinal * eligible).sum(1), eligible.sum(1)), 1
            ).cpu()
        )
        if len(latencies) < 32:
            single = {k: v[:1] for k, v in scene.items()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            net(single, noise=noise[:1])
            torch.cuda.synchronize()
            latencies.append(1000 * (time.perf_counter() - start))
    x = torch.cat(parts)
    diag = torch.cat(diagnostics).double().sum(0)
    return dict(
        indices=list(indices),
        coverage=torch.cat(coverage),
        coverage_columns=["actor_oracle_m","joint_minus_actor_m","duplicate_world_rms_lt_0p25m","scored_actors"],
        values=x,
        metrics=dict(zip(COLUMNS, x.double().mean(0).tolist())),
        turn_outside=float(diag[1] / diag[0].clamp_min(1)),
        turn_count=int(diag[0]),
        progress_mae=float(diag[2] / diag[3].clamp_min(1)),
        latency_ms_p50=float(np.percentile(latencies, 50)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
    )


def train_run(
    train,
    val,
    manifest,
    preset,
    variant,
    seed,
    mode,
    micro,
    terminal,
    scale,
    device,
    *,
    root=None,
    model_builder=build,
):
    out = (ROOT if root is None else root) / f"{mode}-{preset}-{variant}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    done = out / "complete.json"
    if done.exists():
        return json.loads(done.read_text())
    net = model_builder(preset, variant, seed, device)
    structured = hasattr(net, "map_embed")
    if not structured:
        micro = 16
    is_pilot = mode == "screen"
    per_epoch = min(32768, len(train)) if is_pilot else len(train)
    epochs = 1 if is_pilot else 40
    steps_per_epoch = math.ceil(per_epoch / BATCH)
    total = epochs * steps_per_epoch
    config = dict(
        preset=preset,
        variant=variant,
        seed=seed,
        sample_budget=per_epoch,
        archive=str(train.path),
        train_scenes=len(train),
        effective_batch=BATCH,
        micro=micro,
        terminal=terminal,
        noise=scale,
    )
    phase_length = min(64, total // 8) if is_pilot else 5 * steps_per_epoch
    plan = dict(
        epochs=epochs,
        total_steps=total,
        peak_lr=0.0003,
        min_lr=0.00001,
        warmup_steps=min(1000, total // 10),
        proposal_steps=phase_length,
        flow_steps=phase_length,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=plan["peak_lr"], weight_decay=0.0001)
    rng = torch.Generator(device=device).manual_seed(10000 + seed)
    step = epoch = offset = 0
    best = math.inf
    clock_total = 0.0
    latest = out / "latest.pt"
    if latest.exists():
        saved = load(latest)
        if (saved["config"], saved["schedule"]) != (config, plan):
            raise ValueError(f"Incompatible checkpoint in {out}")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        rng.set_state(saved["rollout_rng"])
        step, epoch, offset, best, clock_total = (
            saved[k] for k in ("step", "epoch", "offset", "best", "seconds")
        )
        del saved
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    log(
        out / "metrics.jsonl",
        event="start_or_resume",
        **config,
        schedule=plan,
        step=step,
        params=params,
        epoch=epoch,
        offset=offset,
    )

    def save(name, ep, off):
        state = dict(
            config=config,
            schedule=plan,
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            epoch=ep,
            offset=off,
            step=step,
            best=best,
            seconds=clock_total,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            rollout_rng=rng.get_state(),
        )
        atomic(out / name, lambda f: torch.save(state, f))

    for e in range(epoch, epochs):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(1000 + seed + e))[
            :per_epoch
        ]
        loader = DataLoader(
            train,
            sampler=order[offset:].tolist(),
            batch_size=micro,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(77 + e),
        )
        net.train()
        opt.zero_grad(set_to_none=True)
        group_start = offset
        clock = time.monotonic()
        term_sum = {}
        for raw in loader:
            span = min(BATCH, per_epoch - group_start)
            sample = move(raw, device)
            n = len(sample[1])
            if not structured:
                sample[0].pop("map_geometry", None)
            phase = (
                "proposal"
                if step < plan["proposal_steps"]
                else "flow"
                if step < plan["proposal_steps"] + plan["flow_steps"]
                else "joint"
            )
            w = plan["warmup_steps"]
            fraction = max(0.0, (step - w) / max(1, total - w - 1))
            lr = (
                plan["peak_lr"] * (step + 1) / w
                if step < w
                else plan["min_lr"]
                + (plan["peak_lr"] - plan["min_lr"]) * (0.5 + 0.5 * math.cos(math.pi * fraction))
            )
            opt.param_groups[0]["lr"] = lr
            temperature = max(0.03, 0.4 * (1 - step / total) ** 2)
            losses = objective(net, sample, phase, rng, temperature, terminal)
            (losses["loss"] * (n / span)).backward()
            for key, val_loss in losses.items():
                term_sum[key] = term_sum.get(key, 0.0) + val_loss.detach() * n / span
            offset += n
            if offset - group_start != span:
                continue
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            group_start = offset
            if step == 1 or step % 16 == 0 or offset == per_epoch:
                log(
                    out / "metrics.jsonl",
                    event="update",
                    step=step,
                    epoch=e + 1,
                    seen=offset,
                    phase=phase,
                    lr=lr,
                    temperature=temperature,
                    seconds=clock_total + time.monotonic() - clock,
                    **{k: v.item() for k, v in term_sum.items()},
                )
            term_sum = {}
            if step % CHECKPOINT_INTERVAL == 0 or offset == per_epoch:
                clock_total += time.monotonic() - clock
                save("latest.pt", e, offset)
                clock = time.monotonic()

        eval_path = out / f"dev-{e + 1:02d}.pt"
        if eval_path.exists():
            stats = load(eval_path)
        else:
            stats = evaluate(net, val, manifest["dev"], micro, scale, device)
            atomic(eval_path, lambda f: torch.save(stats, f))
        score = stats["metrics"]["minFDE"]
        if score < best:
            best = score
            save("best.pt", e + 1, 0)
        if not is_pilot:
            save(f"epoch-{e + 1:02d}.pt", e + 1, 0)
        log(out / "metrics.jsonl", event="validation", epoch=e + 1, step=step, **stats["metrics"])
        offset = 0
        save("latest.pt", e + 1, 0)

    stats = load(out / f"dev-{epochs:02d}.pt")
    result = dict(
        config=config,
        steps=step,
        params=params,
        best_dev_minFDE=best,
        seconds=clock_total,
        last_dev=stats["metrics"],
        turn_outside=stats["turn_outside"],
        progress_mae=stats["progress_mae"],
        latency_ms_p50=stats["latency_ms_p50"],
        latency_ms_p95=stats["latency_ms_p95"],
        nfe=1 if variant == "direct" else 4,
        seen=epochs * per_epoch,
    )
    if not is_pilot:
        net.load_state_dict(load(out / "best.pt")["model"])
        stats = evaluate(net, val, range(len(val)), micro, scale, device)
        atomic(out / "full.pt", lambda f: torch.save(stats, f))
        result["full"] = stats["metrics"]
    save_json(done, result)
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "complete.json").exists():
        return
    if not (E1 / "complete.json").exists():
        raise RuntimeError("E1 must finish before scaling")
    torch.set_num_threads(2)
    snapshot = ROOT / "source.tar"
    if not snapshot.exists():

        def archive(files):
            with tarfile.open(fileobj=files, mode="w") as tar:
                for name in (
                    "model.py",
                    "model_t2.py",
                    "av2_data.py",
                    "train.py",
                    "experiment.py",
                    "scale_experiment.py",
                    "experiment_report.py",
                    "flowtrajectory-scaling.service",
                    "flowtrajectory-scaling.path",
                ):
                    folder = Path(__file__).resolve().parent if name.endswith(".py") else Path("ops/systemd")
                    tar.add(folder / name, arcname=name)

        atomic(snapshot, archive)
    device = torch.device("cuda")
    manifest = load(E1 / "baseline.pt")
    e1 = json.loads((E1 / "summary.json").read_text())
    development = [r for r in e1 if r["split"] == "dev" and r["selected"]]
    means = [statistics.mean(r["minFDE"] for r in development if r["terminal"] == term) for term in (0, 1)]
    term = int(means[1] < means[0])
    scale = next(r["scale"] for r in development if r["terminal"] == term)

    train = Scenarios("data/av2/train.tar", structured_map=True)
    val = Scenarios("data/av2/val.tar", structured_map=True, return_ids=True)
    if manifest["scenes"] != val.scene_ids:
        raise ValueError("Validation indices changed")
    profile = run_profile(train, device)
    micro = profile["micro"]

    def run(preset, variant, seed, mode):
        train.structured_map = val.structured_map = not preset.isdigit()
        return train_run(
            train,
            val,
            manifest,
            preset,
            variant,
            seed,
            mode,
            micro,
            term if preset.isdigit() else 1,
            scale if variant == "flow" else 0.0,
            device,
        )

    screens = []
    from experiment_report import render_scaling

    def screen(size, var, seed):
        r = run(size, var, seed, "screen")
        screens.append(r)
        save_json(ROOT / "screening.json", screens)
        render_scaling(ROOT, screens)
        return r

    for size in ("96", "256", "small", "base"):
        screen(size, "flow", 19)

    size = min(screens[-2:], key=lambda r: r["best_dev_minFDE"])["config"]["preset"]
    direct = screen(size, "direct", 19)
    refiner = screen(size, "refiner", 19)
    deterministic = min((direct, refiner), key=lambda r: r["best_dev_minFDE"])["config"]["variant"]
    winners = []
    for seed in (19, 42, 73):
        pair = []
        for var in (deterministic, "flow"):
            matches = [
                r
                for r in screens
                if (r["config"]["preset"], r["config"]["variant"], r["config"]["seed"]) == (size, var, seed)
            ]
            pair.append(matches[0] if matches else screen(size, var, seed))
        winners.append(min(pair, key=lambda r: r["best_dev_minFDE"])["config"]["variant"])

    advancing = [deterministic] if winners == [deterministic] * 3 else [deterministic, "flow"]
    save_json(ROOT / "selection.json", dict(preset=size, screening_winners=winners, advancing=advancing))
    formal = []
    for seed in (19, 42, 73):
        for var in advancing:
            formal.append(run(size, var, seed, "formal"))
            save_json(ROOT / "formal.json", formal)
            render_scaling(ROOT, screens + formal)
    save_json(ROOT / "complete.json", dict(formal=formal, screening=screens))


if __name__ == "__main__":
    main()
