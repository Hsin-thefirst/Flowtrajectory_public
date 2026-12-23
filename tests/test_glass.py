import math

import torch

from glass.model import Frame, GlassBase, KNOTS
from glass.sampler import sample


def check_sampler():
    noise = torch.randn(3, 2, 6, 3, KNOTS, 2, dtype=torch.float64)
    f = lambda x, t: x.sin() - t
    direct = noise[0]
    for j in range(12):
        direct = direct + f(direct, j/12) / 12
    torch.testing.assert_close(sample(f, noise[:1], 12), direct)


    x = torch.zeros_like(noise[0])
    for k, eps in enumerate(noise):
        a, b = k/3, (k+1)/3
        rho = a*(1-b)/(b*(1-a))
        g = rho*(1-b)/(1-a)
        alpha, sigma = b-g*a, (1-b)*math.sqrt(1-rho**2)
        y = g*x + eps
        for j in range(4):
            s = j/4
            sd = 1-s+s*sigma
            if j == 0:
                obs, t = (eps if k == 0 else x), a
            else:
                mu = noise.new_tensor([a, s*alpha+g*a])
                var = (1-a)**2
                cov = noise.new_tensor([[var, g*var], [g*var, sd**2+g*g*var]])
                w = torch.linalg.solve(cov, mu)
                p = w @ mu
                t = float(1/(1+p.rsqrt()))
                obs = t*(w[0]*x + w[1]*y)/p
            denoised = obs + (1-t)*f(obs, t)
            w1 = (sigma-1)/sd
            y = y + (w1*y + (alpha-s*alpha*w1)*denoised - g*w1*x)/4
        x = y
    torch.testing.assert_close(sample(f, noise, 4), x)

    torch.testing.assert_close(sample(lambda y,t: (2-y)/(1-t), noise, 4), torch.full_like(x, 2))


def batch():
    obs = torch.ones(2, 3, 50, dtype=torch.bool)
    obs[0, 2] = False
    history = torch.randn(2, 3, 50, 6)
    angle = history[..., 4].clone()
    history[..., 4:] = torch.stack((angle.cos(), angle.sin()), -1)
    scene = dict(history=history, observed=obs, actor_type=torch.zeros(2, 3, dtype=torch.long),
                 scored=torch.tensor([[True, True, False], [True, False, True]]),
                 lanes=torch.randn(2, 4, 4), lane_valid=torch.tensor([[True]*4, [False]*4]),
                 lane_type=torch.zeros(2, 4, dtype=torch.long), map_geometry=torch.randn(2, 4, 15))
    return scene, torch.randn(2, 3, 60, 2), scene['scored'][..., None].expand(-1, -1, 60)


def check_model():
    scene, future, valid = batch()
    model = GlassBase()
    assert sum(p.numel() for p in model.parameters()) == 9710210
    assert sum(p.numel() for p in GlassBase(rank=None).parameters()) == 10723970
    frame = Frame.from_scene(scene)
    recovered = frame.decode(frame.residual(future)[:, None])
    torch.testing.assert_close(recovered[:, 0, :, 4::5], future[:, :, 4::5], atol=1e-5, rtol=1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model.loss(scene, future, valid)
        loss.backward()
        assert torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True) > 0
        opt.step()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    eps = torch.randn(3, 2, 6, 3, KNOTS, 2)
    pred = model.generate(scene, eps)
    assert pred.shape == (2, 6, 3, 60, 2) and torch.isfinite(pred).all()
    assert not pred[0, :, 2].any()
    order = torch.tensor([2, 0, 1])
    perm = {k: v[:, order] if k in ('history', 'observed', 'actor_type', 'scored') else v
            for k, v in scene.items()}
    torch.testing.assert_close(model.generate(perm, eps[:, :, :, order]), pred[:, :, order],
                               atol=1e-4, rtol=1e-4)
    empty = {k: v[:, :0] if k in ('lanes', 'lane_valid', 'lane_type', 'map_geometry') else v
             for k, v in scene.items()}
    assert torch.isfinite(model.generate(empty, eps)).all()
    changed = eps.clone()
    changed[-1] *= -1
    assert not torch.allclose(model.generate(scene, changed), pred)
    print('PASS GLASS transitions, training gradients, motion inversion, joint worlds and masks')


if __name__ == '__main__':
    torch.manual_seed(19)
    check_sampler()
    check_model()
