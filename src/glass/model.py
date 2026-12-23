from typing import NamedTuple

import torch
from torch import nn

from .layers import Block, FutureBlock, mlp
from .sampler import sample

KNOTS = 12
STRIDE = 60 // KNOTS


class Frame(NamedTuple):
    origin: torch.Tensor
    rotation: torch.Tensor
    velocity: torch.Tensor

    @classmethod
    def from_scene(cls, scene):
        history = scene['history']
        tick = torch.arange(history.size(2), device=history.device)
        last = (scene['observed'] * tick).amax(-1)
        state = history.gather(2, last[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        c, s = state[..., 4:].unbind(-1)
        rotation = torch.stack((c, -s, s, c), -1).unflatten(-1, (2, 2))
        return cls(state[..., :2], rotation, state[..., 2:4])

    def residual(self, future):

        knots = future[..., STRIDE-1::STRIDE, :]
        seconds = torch.arange(1, KNOTS+1, device=future.device)[:, None] * (STRIDE / 10)
        return (knots - self.origin.unsqueeze(-2) - seconds * self.velocity.unsqueeze(-2)) @ self.rotation

    def positions(self, residual):
        seconds = torch.arange(1, KNOTS+1, device=residual.device)[:, None] * (STRIDE / 10)
        cv = self.origin.unsqueeze(-2) + seconds * self.velocity.unsqueeze(-2)
        return cv[:, None] + residual @ self.rotation[:, None].transpose(-1, -2)

    def decode(self, residual):
        knots = self.positions(residual)
        start = self.origin[:, None, :, None].expand_as(knots[..., :1, :])
        nodes = torch.cat((start, knots), -2)
        delta = nodes.diff(dim=-2)
        slopes = torch.cat((delta[..., :1, :], (delta[..., 1:, :] + delta[..., :-1, :]) / 2,
                            delta[..., -1:, :]), -2)
        u = torch.arange(1, STRIDE+1, device=knots.device)[:, None] / STRIDE
        return (nodes[..., :-1, None, :] + u.square() * (3-2*u) * delta.unsqueeze(-2)
                + u * (1-u).square() * slopes[..., :-1, None, :]
                - u.square() * (1-u) * slopes[..., 1:, None, :]).flatten(-3, -2)


class Context(NamedTuple):
    frame: Frame
    actors: torch.Tensor
    maps: torch.Tensor
    centers: torch.Tensor
    visible: torch.Tensor
    scored: torch.Tensor


class SceneEncoder(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.history = mlp(7, d, d)
        self.kind = nn.Embedding(10, d)
        self.pose = mlp(7, d, d)
        self.lane = mlp(19, d, d)
        self.lane_type = nn.Embedding(4, d)
        self.history_blocks = nn.ModuleList(Block(d, heads, 4*d) for _ in range(3))
        self.map_blocks = nn.ModuleList(Block(d, heads, 4*d) for _ in range(2))
        self.interactions = nn.ModuleList(Block(d, heads, 4*d, True) for _ in range(4))

    def forward(self, scene):
        obs, hist = scene['observed'], scene['history']
        frame = Frame.from_scene(scene)
        b, a, length = obs.shape
        tick = torch.arange(length, device=obs.device)
        last = (obs * tick).amax(-1)
        age = ((tick - length + 1) / 10).expand(b, a, -1)
        with torch.autocast(hist.device.type, enabled=False):
            local = torch.cat(((hist[..., :2]-frame.origin.unsqueeze(2)) @ frame.rotation / 10,
                               hist[..., 2:4] @ frame.rotation / 10,
                               hist[..., 4:] @ frame.rotation, age[..., None]), -1)
        x = self.history(local.masked_fill(~obs[..., None], 0.)).flatten(0, 1)
        for block in self.history_blocks:
            x = block(x, obs.flatten(0, 1))
        actors = x[torch.arange(b*a, device=x.device), last.flatten()].view(b, a, -1)
        pose = torch.cat((frame.origin / 10, frame.velocity / 10, frame.rotation[..., :, 0],
                          (last[..., None] - length + 1) / 10), -1)
        actors = actors + self.pose(pose) + self.kind(scene['actor_type'])


        visible = scene['lane_valid']
        lanes = scene['lanes']
        centers = (lanes[..., :2] + lanes[..., 2:]) / 2
        features = torch.cat((centers / 10, (lanes[..., 2:] - lanes[..., :2]) / 10,
                              scene['map_geometry']), -1)
        maps = self.lane(features) + self.lane_type(scene['lane_type'])
        if maps.size(1) == 0:
            maps = actors.new_zeros(b, 1, actors.size(-1))
            visible = visible.new_zeros(b, 1)
            centers = centers.new_zeros(b, 1, 2)
        for block in self.map_blocks:
            maps = block(maps, visible)
        bias = -torch.cdist(frame.origin, centers).square() / 200
        for block in self.interactions:
            actors = block(actors, obs.any(-1), maps, visible, bias)
        return Context(frame, actors, maps, centers, visible, scene['scored'])


class JointDynamics(nn.Module):
    def __init__(self, d, heads, rank):
        super().__init__()
        self.motion = mlp(4, d, d)
        self.clock = mlp(3, d, d)
        self.horizon = nn.Parameter(torch.randn(KNOTS, d) * .02)
        self.blocks = nn.ModuleList(FutureBlock(d, heads, 4*d, rank) for _ in range(5))
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def memory(self, ctx):
        return [layer.map.memory(ctx.maps) for layer in self.blocks]

    def forward(self, ctx, memory, state, time, scale):

        with torch.autocast(state.device.type, enabled=False):
            gain = time / (time.square() + (1-time).square())
            anchor = ctx.frame.positions(state * scale * gain[:, None, None, None, None])
            bias = -torch.cdist(anchor.flatten(1, 3), ctx.centers).square() / 200
        clock = self.clock(torch.stack((time, (time*torch.pi).sin(), (time*torch.pi).cos()), -1))
        cond = ctx.actors[:, None] + clock[:, None, None]
        x = self.motion(torch.cat((state, anchor / 10), -1)) + cond.unsqueeze(-2) + self.horizon
        for block, kv in zip(self.blocks, memory):
            x = block(x, cond, ctx.scored, kv, ctx.visible, bias)
        return self.output(x).float()


class GlassBase(nn.Module):
    def __init__(self, rank=96):
        super().__init__()
        self.encoder = SceneEncoder(192, 6)
        self.dynamics = JointDynamics(192, 6, rank)
        self.register_buffer('scale', torch.ones(KNOTS, 2))

    def loss(self, scene, future, valid):
        ctx = self.encoder(scene)
        with torch.autocast(future.device.type, enabled=False):
            clean = ctx.frame.residual(future)[:, None] / self.scale
        mask = valid[..., STRIDE-1::STRIDE] & ctx.scored[..., None]
        if not mask[ctx.scored].all() or not ctx.scored.any(1).all():
            raise ValueError('Expected full future knots for all AV2 scored actors')
        clean = clean.masked_fill(~mask[:, None, :, :, None], 0.)
        noise = torch.randn_like(clean)
        time = torch.rand(len(clean), device=clean.device)
        state = torch.lerp(noise, clean, time[:, None, None, None, None])
        pred = self.dynamics(ctx, self.dynamics.memory(ctx), state, time, self.scale)
        errors = (pred - (clean - noise)).square().mean(-1).squeeze(1)
        return ((errors * mask).sum((1, 2)) / mask.sum((1, 2))).mean()

    @torch.no_grad()
    def generate(self, scene, innovations, steps=4):
        ctx = self.encoder(scene)
        memory = self.dynamics.memory(ctx)

        def velocity(x, t):
            return self.dynamics(ctx, memory, x, x.new_full((len(x),), t), self.scale)

        residual = sample(velocity, innovations, steps) * self.scale
        with torch.autocast(residual.device.type, enabled=False):
            xy = ctx.frame.decode(residual)
        return xy.masked_fill(~ctx.scored[:, None, :, None, None], 0.)
