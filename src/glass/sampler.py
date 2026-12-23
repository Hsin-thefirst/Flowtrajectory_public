import math

import torch


@torch.no_grad()
def sample(velocity, innovations, steps):
    if steps < 1 or not len(innovations):
        raise ValueError("GLASS requires positive outer and inner step counts")
    count = len(innovations)
    x = torch.zeros_like(innovations[0])
    for k, noise in enumerate(innovations):
        a, b = k / count, (k + 1) / count
        rho = a * (1 - b) / ((1 - a) * b)
        gamma = rho * (1 - b) / (1 - a)
        alpha = b - gamma * a
        sigma = (1 - b) * math.sqrt(1 - rho**2)



        z = noise
        for j in range(steps):
            s = j / steps
            u, v = s * alpha, 1 + s * (sigma - 1)
            if k == 0 and j == 0:
                t, y = 0., z
            else:
                snr = math.hypot(a / (1 - a), u / v)
                t = snr / (1 + snr)
                y = (a / (1 - a)**2 * x + u / v**2 * z) / (snr * (1 + snr))
            clean = y + (1 - t) * velocity(y, t)
            z = z + (alpha * clean + (sigma - 1) * z) / (v * steps)
        x = gamma * x + z
    return x
