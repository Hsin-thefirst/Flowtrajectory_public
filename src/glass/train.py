import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from av2_data import Scenarios, collate
from .records import COLUMNS, atomic, collate_ids, join_rows, keyed_noise, load, log, save_json
from .records import move
from .model import Frame, GlassBase, KNOTS, STRIDE

RANK = {'base': None, 'compact': 96}[os.getenv('GLASS_VARIANT', 'compact')]
OUT = Path('runs/glass-base') / ('recovery-19' if RANK is None else 'compact-19')
RECOVERY_STEP = 48384
RECOVERY_LR = 5e-5
SEED, EPOCHS, BATCH, MICRO = 19, 40, 64, 4
OUTER, INNER = 3, 4
WORKERS = 4


def loader(data, indices, with_ids=False):
    return DataLoader(Subset(data, indices), batch_size=MICRO, num_workers=WORKERS,
                      pin_memory=torch.cuda.is_available(), collate_fn=collate_ids if with_ids else collate,
                      generator=torch.Generator().manual_seed(619))


@torch.no_grad()
def calibrate(train):
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(619))[:4165]
    squares = torch.zeros(KNOTS, 2, dtype=torch.double)
    total = 0
    for scene, future, valid in loader(train, order.tolist()):
        mask = scene['scored'] & valid[..., STRIDE-1::STRIDE].all(-1)
        residual = Frame.from_scene(scene).residual(future)[mask]
        squares += residual.double().square().sum(0)
        total += len(residual)
    if not total or not torch.isfinite(squares).all():
        raise ValueError('Invalid training calibration')
    return (squares/total).sqrt().clamp_min(.1).float()


@torch.inference_mode()
def evaluate(net, val, indices, outer, device):
    net.eval()
    rows = []
    for raw, ids in loader(val, indices, True):
        scene, future, valid = move(raw, device)
        scored = scene['scored']
        if not valid[scored].all() or not scored.any(1).all():
            raise ValueError('AV2 evaluation requires complete scored trajectories')
        shape = (len(ids), 6, future.size(1), KNOTS, 2)
        noise = torch.stack([keyed_noise(ids, shape, 321+k) for k in range(outer)]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            xy = net.generate(scene, noise, OUTER * INNER // outer)
        mask = valid & scene['scored'][..., None]

        row = join_rows(xy, xy.new_full((len(ids), 6), 1/6), future, mask)
        err = (xy[..., -1, :] - future[:, None, :, -1, :]).norm(dim=-1)
        row[:, 4] = ((err.mean(1)*scored).sum(1)/scored.sum(1)).cpu()
        oracle = (err.amin(1)*scored).sum(1)/scored.sum(1)
        left, right = torch.triu_indices(6, 6, 1, device=device)
        endpoints = xy[..., -1, :]
        distances = (endpoints[:, left]-endpoints[:, right]).square().sum((-1, -2))
        duplicate = distances.amin(1) < .25**2 * scored.sum(1)
        rows.append(torch.column_stack((row, oracle.cpu(), scored.sum(1).cpu(), duplicate.cpu())))
    values = torch.cat(rows)
    if not torch.isfinite(values).all():
        raise FloatingPointError('Non-finite validation result')
    columns = COLUMNS.copy()
    columns[4] = 'uniform_expected_FDE'
    columns += ['actor_oracle', 'scored_actors', 'duplicate_rate']
    return dict(indices=list(indices), values=values, columns=columns,
                metrics=dict(zip(columns, values.double().mean(0).tolist())))


def save_checkpoint(out, net, opt, config, step, best, device):
    state = dict(config=config, model=net.state_dict(), optimizer=opt.state_dict(), step=step,
                 best=best, cpu=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state() if device.type == 'cuda' else None)
    atomic(out/'latest.pt', lambda f: torch.save(state, f))


def fit(net, train, val, dev, device, out):
    groups = math.ceil(len(train)/BATCH)
    limit = groups*EPOCHS
    config = dict(seed=SEED, epochs=EPOCHS, updates=limit, batch=BATCH, micro=MICRO,
                  train=len(train), dev=len(dev), outer=OUTER, inner=INNER, knots=KNOTS,
                  source='iid normal', calibration='train RMS, seed 619', objective='CondOT FM',
                  optimizer='AdamW', peak_lr=3e-4, min_lr=1e-5, warmup=min(1000, limit//10),
                  weight_decay=1e-4, parameters=sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=config['peak_lr'], weight_decay=config['weight_decay'])
    step, best = 0, float('inf')
    if (out/'latest.pt').exists():
        state = load(out/'latest.pt')
        if 'recovery_step' in state['config']:
            config.update(recovery_step=RECOVERY_STEP, recovery_lr=RECOVERY_LR)
        elif state['step'] != RECOVERY_STEP:
            raise RuntimeError('Unexpected original checkpoint step')
        if state['config'] != config:
            raise RuntimeError('Resume configuration differs from checkpoint')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        step, best = state['step'], state['best']
        torch.set_rng_state(state['cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda'])
        del state
    else:
        net.scale.copy_(calibrate(train))
    config.update(recovery_step=RECOVERY_STEP, recovery_lr=RECOVERY_LR)
    save_json(out/'config.json', dict(config, scale_m=net.scale.tolist()))
    journal = out/'metrics.jsonl'
    log(journal, event='start', step=step, job=os.getenv('SLURM_JOB_ID'),
        torch=str(torch.__version__), device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu')
    start = time.monotonic()
    while step < limit:
        epoch, offset = divmod(step, groups)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(10000+SEED+epoch))
        batches = loader(train, order[offset*BATCH:].tolist())
        net.train()
        seen = 0
        total = 0.
        for raw in batches:
            scene, target, mask = move(raw, device)
            span = min(BATCH, len(train) - (step % groups)*BATCH)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = net.loss(scene, target, mask) * (len(target)/span)
            loss.backward()
            total = total + loss.detach()
            seen += len(target)
            if seen < span:
                continue
            assert seen == span
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            warm = config['warmup']
            frac = max(0, step-warm)/max(1, limit-warm-1)
            lr = (config['peak_lr']*(step+1)/warm if step < warm else
                  config['min_lr'] + .5*(config['peak_lr']-config['min_lr'])*(1+math.cos(math.pi*frac)))
            if step >= RECOVERY_STEP:
                progress = (step - RECOVERY_STEP) / (limit - RECOVERY_STEP - 1)
                lr = config['min_lr'] + (RECOVERY_LR - config['min_lr']) * (1 + math.cos(math.pi * progress)) / 2
            opt.param_groups[0]['lr'] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 32 == 0:
                log(journal, event='update', step=step, loss=total.item(), grad=norm.item(), lr=lr,
                    session_s=time.monotonic()-start)
            seen, total = 0, 0.
            if (step == 1 or step % 128 == 0) and step % groups:
                save_checkpoint(out, net, opt, config, step, best, device)
        assert step == (epoch+1)*groups
        stats = evaluate(net, val, dev, OUTER, device)
        atomic(out/f'dev-{step}.pt', lambda f: torch.save(stats, f))
        score = stats['metrics']['minFDE']
        if score < best:
            best = score
            atomic(out/'best.pt', lambda f: torch.save(dict(step=step, model=net.state_dict()), f))
        log(journal, event='dev', epoch=epoch+1, step=step, **stats['metrics'])
        save_checkpoint(out, net, opt, config, step, best, device)


def report(net, val, dev, device, out):
    selected = load(out/'best.pt')
    net.load_state_dict(selected['model'])
    result = dict(selected_step=selected['step'], nfe=OUTER*INNER, full_scenes=len(val))
    if device.type == 'cuda':
        result['train_and_dev_peak_bytes'] = torch.cuda.max_memory_allocated()
    keep = np.ones(len(val), dtype=bool)
    keep[dev] = False
    fde = {}
    for name, outer in [('glass', OUTER), ('euler', 1)]:
        path = out/f'{name}-full.pt'
        start = time.monotonic()
        stats = evaluate(net, val, range(len(val)), outer, device)
        result[name+'_evaluation_seconds'] = time.monotonic()-start
        atomic(path, lambda f: torch.save(stats, f))
        fde[name] = stats['values'][:, 0].double().numpy()[keep]
        result[name] = stats['metrics']
    gain = fde['euler'] - fde['glass']
    rng = np.random.default_rng(SEED)
    ci = np.percentile([rng.choice(gain, len(gain)).mean() for _ in range(2000)], [2.5, 97.5])
    result['non_dev'] = dict(scenes=len(gain), glass=float(fde['glass'].mean()),
                             euler=float(fde['euler'].mean()), gain_m=float(gain.mean()), ci95_m=ci.tolist())
    save_json(out/'result.json', result)
    print(result, flush=True)


def main():
    if (OUT/'result.json').exists():
        print('Run already complete')
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This run requires a BF16 CUDA GPU')
    device = torch.device('cuda')
    train = Scenarios('data/av2/train.tar', structured_map=True)
    val = Scenarios('data/av2/val.tar', structured_map=True, return_ids=True)
    split = Path(__file__).resolve().parents[2] / "results/dev-indices.json"
    dev = json.loads(split.read_text())
    if len(train) != 199908 or len(val) != 24988:
        raise ValueError("Expected official AV2 motion forecasting train and validation archives")
    if len(dev) != 4165 or len(set(dev)) != 4165 or not set(dev) <= set(range(len(val))):
        raise ValueError("Unexpected development split")
    manifest = Path("runs/terminal-v1/baseline.pt")
    order = Path("runs/t3-screen/training-scene-order.pt")
    if manifest.exists() and val.scene_ids != load(manifest)["scenes"]:
        raise ValueError("Validation scene order changed")
    if order.exists() and train.scene_ids != load(order):
        raise ValueError("Training order changed")
    if not set(train.scene_ids).isdisjoint(val.scene_ids):
        raise ValueError('Train/validation overlap')

    probe = GlassBase(rank=RANK).to(device)
    batch = move(collate([train[i] for i in range(MICRO)]), device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = probe.loss(*batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(probe.parameters(), 1., error_if_nonfinite=True)
    evaluate(probe, val, dev[:MICRO], OUTER, device)
    print('PASS AV2 BF16 backward and GLASS sampling', flush=True)
    del probe, batch, loss
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    net = GlassBase(rank=RANK).to(device)
    fit(net, train, val, dev, device, OUT)
    report(net, val, dev, device, OUT)


if __name__ == '__main__':
    main()
