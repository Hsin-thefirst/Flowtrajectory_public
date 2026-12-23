import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class JointFlow(nn.Module):
    segments = 6
    frames = 10
    modes = 6

    def __init__(self, width=128, heads=4):
        super().__init__()
        self.history = mlp(7, width, width)
        self.time_pool = nn.Linear(width, 1)
        self.actor_type = nn.Embedding(10, width)
        self.lane = mlp(4, width, width)
        self.lane_type = nn.Embedding(4, width)
        self.scene_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.scene_norm = nn.LayerNorm(width)
        self.world = nn.Parameter(torch.randn(self.modes, width) * 0.1)
        self.propose = mlp(width, width, self.segments * 2)
        self.interaction = mlp(4, width, 2)
        self.tangent = mlp(width + 4, width, 2)
        self.score_actor = mlp(width + self.segments * 2 + 1, width, width)
        self.score = mlp(2 * width, width, 1)
        self.route_query = nn.Linear(width, width)
        self.route_key = nn.Linear(width, width)
        self.segment = nn.Parameter(torch.randn(self.segments, width) * 0.1)
        self.flow_input = mlp(5, width, width)
        self.temporal = nn.TransformerEncoderLayer(width, heads, width * 3, 0., batch_first=True, norm_first=True)
        self.social = nn.MultiheadAttention(width, heads, batch_first=True)
        self.velocity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        self.register_buffer("residual_scale", torch.ones(self.segments, 1))
        self.register_buffer("fraction", torch.arange(1, self.frames + 1) / self.frames)

    def encode(self, history, observed, actor_type, lanes, lane_valid, lane_type, scored):

        active = observed.any(-1)
        if (scored & ~active).any() or not scored.any(-1).all():
            raise ValueError("Each scene needs a scored actor and every scored actor needs history")
        history = history.masked_fill(~observed[..., None], 0.)
        b, a, h, _ = history.shape
        times = torch.arange(h, device=history.device)
        last = (observed * times).amax(-1)
        origin = history[..., :2].gather(2, last[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        age = ((times + 1 - h) / 10.).expand(b, a, -1)
        features = torch.cat(((history[..., :2] - origin.unsqueeze(2)) / 10.,
                              history[..., 2:4] / 10., history[..., 4:6], age[..., None]), -1)
        tokens = self.history(features)
        weights = self.time_pool(tokens).squeeze(-1).masked_fill(~observed, torch.finfo(tokens.dtype).min)
        actors = (weights.softmax(-1)[..., None] * tokens).sum(2)
        actors = actors + self.actor_type(actor_type.masked_fill(~active, 0))

        lanes = lanes.masked_fill(~lane_valid[..., None], 0.)
        maps = self.lane(lanes / 10.) + self.lane_type(lane_type.masked_fill(~lane_valid, 0))
        actors = actors + self.lane(torch.cat((origin, origin), -1) / 10.)
        memory = torch.cat((actors, maps), 1)
        padding = ~torch.cat((active, lane_valid), 1)
        context = self.scene_attention(actors, memory, memory, key_padding_mask=padding, need_weights=False)[0]
        actors = self.scene_norm(actors + context)
        world = actors[:, None] + self.world[None, :, None]
        last_v = history[..., 2:4].gather(2, last[..., None, None].expand(-1, -1, 1, 2)).squeeze(2) / 10.
        delta = self.propose(world).unflatten(-1, (self.segments, 2)) + last_v[:, None, :, None]
        knots = delta.cumsum(-2)

        knots = knots + origin[:, None, :, None] / 10.
        start = (origin[:, None, :, None] / 10.).expand_as(knots[..., :1, :])

        pos = knots.transpose(2, 3)
        displacement = delta.transpose(2, 3)
        distance = torch.cdist(pos.float(), pos.float())
        neighbor = scored[:, None, None, None, :] & ~torch.eye(a, device=pos.device, dtype=torch.bool)
        weights = (-distance).masked_fill(~neighbor, -1e8).softmax(-1) * neighbor
        total = weights.sum(-1, keepdim=True)
        geometry = torch.cat((weights @ pos - total * pos,
                              weights @ displacement.float() - total * displacement), -1)
        knots = knots + (total * self.interaction(geometry)).transpose(2, 3)
        prev = torch.cat((start, knots[..., :-1, :]), -2)

        mid = (prev + knots) / 2
        line_start = lanes[:, None, None, None, :, :2] / 10.
        direction = (lanes[:, None, None, None, :, 2:] / 10.) - line_start
        offset = mid.unsqueeze(-2) - line_start
        along = ((offset * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
        distance2 = (offset - along[..., None] * direction).square().sum(-1)
        query = world.unsqueeze(-2) + self.segment
        affinity = torch.einsum("bkasd,bld->bkasl", self.route_query(query), self.route_key(maps))
        affinity = affinity / actors.shape[-1] ** 0.5 - distance2 / 2
        valid = lane_valid[:, None, None, None]
        weights = affinity.masked_fill(~valid, torch.finfo(affinity.dtype).min).softmax(-1) * valid
        route = torch.einsum("bkasl,bld->bkasd", weights, maps)
        return knots, query + route, start, active

    def field(self, residual, t, condition, base, scored):
        b, k, a, s, d = condition.shape
        features = torch.cat((residual, base,
                              t.reshape(b, 1, 1, 1, 1).expand(b, k, a, s, 1)), -1)
        tokens = condition + self.flow_input(features)
        tokens = self.temporal(tokens.reshape(-1, s, d)).reshape(b, k, a, s, d)
        agents = tokens.transpose(2, 3).reshape(-1, a, d)
        padding = ~scored[:, None, None].expand(b, k, s, a).reshape(-1, a)
        update = self.social(agents, agents, agents, key_padding_mask=padding, need_weights=False)[0]
        agents = (agents + update).reshape(b, k, s, a, d).transpose(2, 3)



        time = t.reshape(b, 1, 1, 1, 1)
        prior_std = 0.25
        variance = (1-time).square() + (prior_std*time).square()
        drift = (prior_std**2*time - (1-time)) / variance
        return drift * residual + prior_std * self.velocity(agents) / variance.sqrt()

    def curve(self, knots, start, condition):
        nodes = torch.cat((start, knots), -2)
        delta = nodes.diff(dim=-2)
        slope = torch.cat((delta[..., :1, :], (delta[..., 1:, :] + delta[..., :-1, :]) / 2,
                           delta[..., -1:, :]), -2)
        context = torch.cat((condition[..., :1, :], condition), -2)
        slope = slope + self.tangent(torch.cat((context, nodes - start, slope), -1))
        u = self.fraction[:, None]
        blend = u.square() * (3 - 2 * u)
        xy = (nodes[..., :-1, None, :] + blend * delta.unsqueeze(-2)
              + u * (1-u).square() * slope[..., :-1, None, :]
              - u.square() * (1-u) * slope[..., 1:, None, :])
        return xy.flatten(-3, -2)

    def sample(self, base, cond, scored, steps, noise):
        state = torch.randn_like(base) if noise is None else noise
        if state.shape != base.shape or steps < 1:
            raise ValueError("Expected positive steps and noise shaped like the six XY knots")
        for i in range(steps):
            time = base.new_full((base.size(0),), i / steps)
            state = state + self.field(state, time, cond, base, scored) / steps
        return base + state * self.residual_scale

    def logits(self, xy, start, condition, scored):
        points = xy[..., 9::10, :]
        points_by_time = points.transpose(2, 3)
        d = torch.cdist(points_by_time.float(), points_by_time.float())
        other = ~torch.eye(d.size(-1), device=d.device, dtype=torch.bool) & scored[:, None, None, None]
        clearance = d.masked_fill(~other, 10.).clamp_max(10.).amin((-3, -1))
        token = self.score_actor(torch.cat((condition.mean(-2), (points-start).flatten(-2),
                                           clearance.unsqueeze(-1)), -1))
        pooled = (token * scored[:, None, :, None]).sum(2) / scored.sum(1)[:, None, None]
        return self.score(torch.cat((pooled, pooled-pooled.mean(1, keepdim=True)), -1)).squeeze(-1)

    def forward(self, scene, steps=4, noise=None):
        base, cond, start, active = self.encode(**scene)
        knots = self.sample(base, cond, scene["scored"], steps, noise)
        xy = self.curve(knots, start, cond)
        probs = self.logits(xy, start, cond, scene["scored"]).softmax(-1)
        return (10 * xy).masked_fill(~active[:, None, :, None, None], 0.), probs

    def loss(self, scene, future, valid, temperature=0.2, *, terminal_weight=0., rollout_rng=None):
        base, cond, start, active = self.encode(**scene)
        labeled = valid & active[..., None]
        scored = scene["scored"]
        mask = labeled & scored[..., None]
        if not mask.flatten(1).any(-1).all():
            raise ValueError("Each training scene needs a labeled scored actor")
        target = future.masked_fill(~labeled[..., None], 0.) / 10.
        coarse = self.curve(base, start, cond)
        ade, fde = world_errors(coarse, target, mask)
        cost = ade + fde
        weight = (-cost.detach() / temperature).softmax(1)
        proposal = (weight * cost).sum(1).mean()
        mode = torch.multinomial(weight, 1).squeeze(1)
        row = torch.arange(len(mode), device=mode.device)
        chosen = base[row, mode][:, None].detach()
        condition = cond[row, mode][:, None]
        residual = (target[:, None, :, 9::10] - chosen) / self.residual_scale
        known = labeled[:, None, :, 9::10, None]
        noise = torch.randn_like(chosen)
        t = torch.rand(len(mode), device=base.device)
        state = torch.where(known, torch.lerp(noise, residual, t[:, None, None, None, None]), noise)
        velocity = self.field(state, t, condition, chosen, scored)
        flow = ((velocity - residual + noise).square().mean(-1, keepdim=True) * known).sum() / known.sum().clamp_min(1)
        estimate = chosen + (state + (1-t[:, None, None, None, None]) * velocity) * self.residual_scale
        shape_ade, _ = world_errors(self.curve(estimate, start[row, mode][:, None], condition), target, mask)
        with torch.set_grad_enabled(torch.is_grad_enabled() and terminal_weight != 0):
            rollout_noise = None if rollout_rng is None else torch.randn(
                base.shape, device=base.device, dtype=base.dtype, generator=rollout_rng)
            knots = self.sample(base, cond, scored, 4, rollout_noise)
            xy = self.curve(knots, start, cond)
            _, final_fde = world_errors(xy, target, mask)
        terminal = final_fde.min(1).values.mean()
        score = F.cross_entropy(self.logits(xy.detach(), start.detach(), cond.detach(), scored), final_fde.detach().argmin(1))
        shape = shape_ade.mean()
        return {"loss": proposal + flow + score + shape + terminal_weight * terminal,
                "proposal": proposal, "flow": flow, "score": score, "shape": shape, "terminal": terminal}


def world_errors(xy, target, valid):
    error = (xy - target[:, None]).norm(dim=-1)
    actor = valid.any(-1)[:, None]
    count = actor.sum(-1).clamp_min(1)
    ade = (error * valid[:, None]).sum(-1) / valid.sum(-1)[:, None].clamp_min(1)
    last = (valid * torch.arange(valid.size(-1), device=valid.device)).amax(-1)
    end = error.gather(-1, last[:, None, :, None].expand(-1, xy.size(1), -1, 1)).squeeze(-1)
    return (ade * actor).sum(-1) / count, (end * actor).sum(-1) / count
