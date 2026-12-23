import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from av2_data import Scenarios, collate
from model import JointFlow, world_errors


def move(batch, device):
    scene, target, mask = batch
    return ({k: v.to(device, non_blocking=True) for k, v in scene.items()},
            target.to(device, non_blocking=True), mask.to(device, non_blocking=True))


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros(9, device=device)
    count = 0
    rng = torch.Generator(device=device).manual_seed(321)
    for batch in loader:
        scene, target, valid = move(batch, device)
        noise = torch.randn((target.size(0), 6, target.size(1), 6, 2), generator=rng, device=device)
        xy, prob = model(scene, noise=noise)
        mask = valid & scene["scored"][..., None]
        ade, fde = world_errors(xy, target, mask)
        best = fde.argmin(1, keepdim=True)
        end = fde.gather(1, best)
        p = prob.gather(1, best)

        cv = scene["history"][:, :, -1, :2, None] + scene["history"][:, :, -1, 2:4, None] * (
            torch.arange(1, 61, device=device)/10)
        _, cv_end = world_errors(cv.transpose(-1,-2)[:, None], target, mask)
        chosen = xy[torch.arange(len(xy), device=device), best.squeeze(1)]
        labeled_actor = mask.any(-1)
        last = (mask * torch.arange(60, device=device)).amax(-1)
        actor_end = (chosen - target).norm(dim=-1).gather(-1, last[..., None]).squeeze(-1)
        actors_per_scene = labeled_actor.sum(1)
        miss = ((actor_end > 2.) & labeled_actor).sum(1) / actors_per_scene
        by_time = chosen.transpose(1, 2)
        separation = torch.cdist(by_time.contiguous(), by_time.contiguous())
        visible = mask.transpose(1, 2)
        pair = visible[..., None] & visible[:, :, None, :]
        pair = pair & ~torch.eye(chosen.size(1), device=device, dtype=torch.bool)
        collided = ((separation < 1.) & pair).any(-1).any(1)
        cr = collided.sum(1) / actors_per_scene
        totals += torch.stack([end.sum(), ade.gather(1, best).sum(), (end+(1-p).square()).sum(),
                               cv_end.sum(), fde.gather(1,prob.argmax(1,keepdim=True)).sum(),
                               miss.sum(), cr.sum(), -p.clamp_min(1e-10).log().sum(), ade.min(1).values.sum()])
        count += target.size(0)
    return dict(zip(("world_minFDE6_m", "ADE_at_minFDE6_m", "Brier_at_minFDE6", "CV_FDE_m",
                     "top1_FDE_m", "actorMR_at_minFDE6", "actorCR_at_minFDE6", "winner_NLL", "world_minADE6_m"),
                    (totals / count).tolist()))


def main():
    p = argparse.ArgumentParser()
    for split in ("train", "val"):
        p.add_argument("--"+split, default=f"data/av2/{split}.tar")
        p.add_argument("--"+split+"-limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "latest.pt"
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f"{checkpoint} exists. Use --resume or another output.")
    torch.manual_seed(19)
    torch.set_num_threads(2)
    device = torch.device(args.device)

    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = JointFlow(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    train = Scenarios(args.train, args.train_limit)
    val = Scenarios(args.val, args.val_limit)
    options = dict(batch_size=args.batch, collate_fn=collate, num_workers=args.workers,
                   pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, **options)
    start_epoch = offset = step = 0
    best = math.inf
    signature = (len(train), len(val), args.batch, args.width, args.epochs)
    if args.resume or args.init:
        saved = torch.load(checkpoint if args.resume else args.init, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        if args.resume:
            if signature != saved["signature"]:
                raise ValueError("Resume requires identical dataset sizes, batch, width, and epochs")
            opt.load_state_dict(saved["optimizer"])
            start_epoch, offset, step, best = (saved[k] for k in ("epoch","offset","step","best"))
            torch.set_rng_state(saved["rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    else:

        sums = torch.zeros(6)
        counts = torch.zeros(6)
        sample = torch.utils.data.Subset(train, range(min(512, len(train))))
        for scene, target, valid in DataLoader(sample, batch_size=32, collate_fn=collate):
            last = scene["history"][:, :, -1]
            cv = last[:, :, None, :2] + last[:, :, None, 2:4] * torch.arange(1, 7)[:, None]
            mask = valid[..., 9::10] & scene["scored"][..., None] & scene["observed"][..., -1:]
            squared = ((target[:, :, 9::10] - cv) / 10.).square().mean(-1)
            sums += (squared * mask).sum((0, 1))
            counts += mask.sum((0, 1))
        model.residual_scale.copy_((sums/counts.clamp_min(1)).sqrt().clamp_min(0.05)[:, None])
    def save(name, epoch, offset):
        tmp = args.output / (name + ".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, offset=offset,
                        step=step, best=best, signature=signature, rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None), tmp)
        os.replace(tmp,args.output / name)

    def record(**stats):
        stats = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **stats}
        line = json.dumps(stats, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with (args.output / "metrics.jsonl").open("a") as stream:
            print(line,file=stream)

    record(resume_step=step, resume_epoch=start_epoch, resume_samples=offset, train=len(train), val=len(val), batch=args.batch, width=args.width, workers=args.workers,
           device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu", bf16=amp, residual_scale_m=(model.residual_scale.flatten()*10).tolist())
    for epoch in range(start_epoch,args.epochs):
        order = torch.randperm(len(train),generator=torch.Generator().manual_seed(100+epoch)).tolist()
        loader = DataLoader(train, sampler=order[offset:], **options)
        model.train()
        clock = time.monotonic()
        processed = 0
        total_steps = math.ceil(len(train)/args.batch) * args.epochs
        for batch in loader:
            scene, target, valid = move(batch, device)
            progress = step / total_steps
            lr = 0.0005 * min(1., (step+1)/min(150, max(1, total_steps//10))) * (0.1+0.9*(1+math.cos(math.pi*progress))/2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                losses = model.loss(scene,target,valid,temperature=max(0.03,0.4*(1-progress)**2))
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step += 1
            offset += len(target)
            processed += len(target)
            if step == 1 or step % 100 == 0:
                record(epoch=epoch+1,step=step,seen=offset,lr=lr,scenes_per_s=processed/(time.monotonic()-clock),
                       peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0,
                       **{k:v.item() for k,v in losses.items()})
            if step % 500 == 0:
                save("latest.pt",epoch,offset)
        metrics = validate(model,val_loader,device)
        record(epoch=epoch+1,step=step,validation=metrics)
        if metrics["Brier_at_minFDE6"] < best:
            best=metrics["Brier_at_minFDE6"]
            save("best.pt",epoch+1,0)
        save(f"epoch-{epoch+1:02d}.pt",epoch+1,0)
        save("latest.pt",epoch+1,0)
        offset=0


if __name__ == "__main__":
    main()
