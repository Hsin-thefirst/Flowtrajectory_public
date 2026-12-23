import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from av2_data import Scenarios, collate
from experiment import save_json


def bases():
    dtype = torch.float64
    time = torch.arange(1, 61, dtype=dtype) / 10
    knots = torch.arange(6, dtype=dtype)
    u = (time[:, None] - knots).clamp(0, 1)
    interval = (time[:, None] - knots).clamp_min(0)
    velocity = u
    acceleration = (interval.square() - (interval - 1).clamp_min(0).square()) / 2
    nodes = torch.cat((torch.zeros(1, 6, dtype=dtype), torch.eye(6, dtype=dtype)))
    delta = nodes.diff(dim=0)
    slope = torch.cat((delta[:1], (delta[:-1] + delta[1:]) / 2, delta[-1:]))
    segment = (torch.arange(60) // 10)
    frac = ((torch.arange(60, dtype=dtype) % 10 + 1) / 10)[:, None]
    position = (nodes[segment] + frac.square() * (3 - 2 * frac) * delta[segment]
                + frac * (1 - frac).square() * slope[segment]
                - frac.square() * (1 - frac) * slope[segment + 1])
    ramp = time / 6
    endpoint_shape = torch.cat((position[:, :5], ramp[:, None]), dim=1)
    return dict(position_fixed_hermite=position, piecewise_velocity=velocity,
                piecewise_acceleration=acceleration, endpoint_shape=endpoint_shape)


def main(samples, dest):
    torch.set_num_threads(2)
    train = Scenarios("data/av2/train.tar", structured_map=True)
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(619))[:samples]
    matrices = bases()
    fits = {name: torch.linalg.pinv(matrix) for name, matrix in matrices.items()}
    stats = {name: torch.zeros(2, dtype=torch.float64) for name in matrices}
    actors = 0
    for scene, future, valid in DataLoader(Subset(train, indices.tolist()), batch_size=8,
                                           collate_fn=collate, num_workers=2):
        mask = scene["scored"]
        assert valid[mask].all() and scene["observed"][..., -1][mask].all()
        last = scene["history"][..., -1, :]
        y = future[mask].double() - last[mask][:, None, :2].double()
        v0 = last[mask][:, None, 2:4].double()
        time = torch.arange(1, 61, dtype=torch.float64)[None, :, None] / 10
        actors += len(y)
        for name, matrix in matrices.items():
            target = y - time * v0 if name == "piecewise_acceleration" else y
            error = (matrix @ (fits[name] @ target) - target).norm(dim=-1)
            stats[name] += torch.stack((error.mean(1).sum(), error[:, -1].sum()))
    result = {}
    assert actors > 0
    for name, matrix in matrices.items():
        assert torch.linalg.matrix_rank(matrix) == 6
        assert (matrix @ fits[name] @ matrix - matrix).abs().max() < 1e-9
        endpoint_noise = matrix[-1].norm().item()
        result[name] = dict(least_squares_reconstruction_ADE_m=float(stats[name][0] / actors),
                            least_squares_reconstruction_FDE_m=float(stats[name][1] / actors),
                            path_noise_gain_per_axis=matrix.square().sum(1).mean().sqrt().item(),
                            endpoint_noise_gain_per_axis=endpoint_noise,
                            condition_number=torch.linalg.cond(matrix).item())
    save_json(Path(dest), dict(split="train", seed=619, scenes=len(indices), scored_actors=actors,
                               note="Fixed linear bases and raw coefficient units. "
                                    "Noise gains assume unit SD per independent coefficient. "
                                    "Reconstruction uses full-future fits for this diagnostic only.",
                               results=result))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])

