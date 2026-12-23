import argparse
from pathlib import Path

import torch

from av2_data import Scenarios
from experiment import atomic, load
from scale_experiment import ROOT, build, evaluate, train_run

RUN = "formal-base-refiner-19"
MANIFEST = Path("runs/terminal-v1/baseline.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check packaged state without CUDA or AV2 data")
    modes.add_argument("--evaluate", type=Path, metavar="OUTPUT", help="Evaluate best.pt on the entire validation set")
    args = parser.parse_args()
    state = load(ROOT / RUN / "latest.pt")
    cfg = state["config"]
    manifest = load(MANIFEST)
    print(f"Completed epochs: {state['epoch']}, optimizer step: {state['step']}, sample offset: {state['offset']}")
    if args.check:
        net = build(cfg["preset"], cfg["variant"], cfg["seed"], torch.device("cpu"))
        net.load_state_dict(state["model"])
        optimizer = torch.optim.AdamW(net.parameters())
        optimizer.load_state_dict(state["optimizer"])
        assert optimizer.state and state["cuda_rng"].numel() and state["rollout_rng"].numel() and manifest["dev"]
        print("Model, optimizer, RNG and validation manifest are readable.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This checkpoint's training configuration requires one CUDA GPU.")
    torch.set_num_threads(2)
    val = Scenarios("data/av2/val.tar", structured_map=True, return_ids=True)
    if val.scene_ids != manifest["scenes"]:
        raise ValueError("The validation archive differs from the original experiment.")
    device = torch.device("cuda")
    if args.evaluate:
        if args.evaluate.exists():
            parser.error(f"Evaluation output already exists: {args.evaluate}")
        best = load(ROOT / RUN / "best.pt")
        net = build(cfg["preset"], cfg["variant"], cfg["seed"], device)
        net.load_state_dict(best["model"])
        result = evaluate(net, val, range(len(val)), cfg["micro"], cfg["noise"], device)
        result.update(checkpoint_epoch=best["epoch"], checkpoint_step=best["step"])
        atomic(args.evaluate, lambda file: torch.save(result, file))
        print(result["metrics"], flush=True)
        return
    train = Scenarios(cfg["archive"], structured_map=True)
    train_run(train, val, manifest, cfg["preset"], cfg["variant"], cfg["seed"], "formal",
              cfg["micro"], cfg["terminal"], cfg["noise"], device)


if __name__ == "__main__":
    main()
