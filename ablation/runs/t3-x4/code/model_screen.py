
import torch
from torch import nn
from torch.nn import functional as F

from model import JointFlow, mlp, world_errors


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, x):
        k, v = self.kv(x).chunk(2, -1)
        keys = self.split(k)
        if getattr(self, "qk_norm", False):
            keys = self.rms(keys)
        return keys, self.split(v)

    @staticmethod
    def rms(x):
        y = x.float()
        return (y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)

    def forward(self, q, memory, allowed=None, bias=None):
        k, v = memory
        if k.size(-2) == 0:
            return self.out(torch.zeros_like(q))

        empty = None if allowed is None else ~allowed.any(-1)
        if empty is not None:
            allowed = allowed.clone()
            allowed[:, 0] |= empty
        mask = None if allowed is None else allowed[:, None, None, :]
        if bias is not None:
            mask = bias[:, None].to(q.dtype).masked_fill(~mask, float("-inf"))
        query = self.split(self.q(q))
        if getattr(self, "qk_norm", False):
            query = self.rms(query)
        if getattr(self, "capture_logits", False):
            with torch.no_grad():
                nq, nk = min(16, query.size(-2)), min(32, k.size(-2))
                content = query[0, :, :nq].float() @ k[0, :, :nk].float().transpose(-2, -1)
                content = content / query.size(-1)**0.5
                valid = allowed[0, :nk] if allowed is not None else slice(None)
                content = content[..., valid].flatten()
                geometry = bias[0, :nq, :nk][..., valid].flatten() if bias is not None else None
                quantiles = torch.tensor([.05, .5, .95], device=q.device)
                self.logit_stats = {
                    "content_q05_q50_q95": content.quantile(quantiles).tolist() if content.numel() else None,
                    "geometry_q05_q50_q95": geometry.float().quantile(quantiles).tolist() if geometry is not None and geometry.numel() else None,
                }
                self.capture_logits = False
        x = F.scaled_dot_product_attention(query, k, v, attn_mask=mask)
        if hasattr(self, "head_gate"):
            x = x * self.head_gate(q).transpose(1, 2).unsqueeze(-1).sigmoid()
        if empty is not None:
            x = x.masked_fill(empty[:, None, None, None], 0)
        return self.out(x.transpose(1, 2).flatten(-2))


class Block(nn.Module):
    def __init__(self, d, h, hidden, dual=False, dropout=0.1):
        super().__init__()
        self.self_attn = Attention(d, h)
        self.cross = Attention(d, h) if dual else None
        self.norm_self = nn.LayerNorm(d)
        self.norm_cross = nn.LayerNorm(d) if dual else None
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, context=None, context_valid=None, bias=None):
        if self.cross is not None:
            x = x + self.dropout(
                self.cross(self.norm_cross(x), self.cross.memory(context), context_valid, bias)
            )
        n = self.norm_self(x)
        x = x + self.dropout(self.self_attn(n, self.self_attn.memory(n), valid))
        return x + self.dropout(self.ff(self.norm_ff(x)))


class FutureBlock(nn.Module):
    def __init__(self, d, h, hidden):
        super().__init__()
        self.temporal, self.social, self.map = [Attention(d, h) for _ in range(3)]
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.modulation = nn.Linear(d, 12 * d)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition, active, kv, map_valid, bias):
        b, k, a, s, d = x.shape
        params = self.modulation(condition).unsqueeze(-2).chunk(12, -1)

        def mod(branch):
            shift, scale, gate = params[3 * branch : 3 * branch + 3]
            return F.layer_norm(x, (d,)) * (1 + scale) + shift, gate

        n, g = mod(0)
        q = n.reshape(-1, s, d)
        x = x + g * self.temporal(q, self.temporal.memory(q)).reshape_as(x)
        n, g = mod(1)
        q = n.transpose(2, 3).reshape(-1, a, d)
        visible = active[:, None, None].expand(b, k, s, a).reshape(-1, a)
        social = self.social(q, self.social.memory(q), visible).reshape(b, k, s, a, d)
        x = x + g * social.transpose(2, 3)
        n, g = mod(2)
        x = x + g * self.map(n.reshape(b, -1, d), kv, map_valid, bias).reshape_as(x)
        n, g = mod(3)
        return x + g * self.ff(n)


class StructuredFlow(nn.Module):
    curve = JointFlow.curve
    logits = JointFlow.logits

    def __init__(self, preset="small", variant="flow"):
        super().__init__()
        d, h, hidden = {"small": (128, 4, 528), "base": (192, 6, 768), "large": (256, 8, 1056)}[preset]
        if variant not in ("flow", "direct", "refiner"):
            raise ValueError(variant)
        self.variant = variant
        self.history = mlp(7, d, d)
        self.actor_type = nn.Embedding(10, d)
        self.pose = nn.Linear(4, d)
        self.motion = mlp(3, d, d)
        self.map_embed = mlp(19, d, d)
        self.lane_type = nn.Embedding(4, d)
        self.history_blocks = nn.ModuleList(Block(d, h, hidden) for _ in range(3))
        self.map_blocks = nn.ModuleList(Block(d, h, hidden) for _ in range(2))
        self.scene_blocks = nn.ModuleList(Block(d, h, hidden, True) for _ in range(4))
        self.proposal_blocks = nn.ModuleList(Block(d, h, hidden, True) for _ in range(2))
        self.future_blocks = nn.ModuleList(FutureBlock(d, h, hidden) for _ in range(3))
        self.world = nn.Parameter(torch.randn(6, d) * 0.05)
        self.knot = nn.Parameter(torch.randn(6, d) * 0.05)
        self.propose = mlp(d, d, 12)
        self.field_embed = mlp(4, d, d)
        self.time = mlp(3, d, d)
        self.velocity = nn.Linear(d, 2)
        nn.init.normal_(self.velocity.weight, std=0.001)
        nn.init.zeros_(self.velocity.bias)
        self.tangent = mlp(d + 4, d, 2)
        self.score_actor = mlp(d + 13, d, d)
        self.score = mlp(2 * d, d, 1)
        self.register_buffer("fraction", torch.arange(1, 11) / 10)
        self.register_buffer("residual_scale", torch.ones(6, 1))

    def encode(self, scene):
        obs = scene["observed"]
        hist = scene["history"].masked_fill(~obs[..., None], 0.0)
        b, a, t, _ = hist.shape
        active = obs.any(-1)
        ticks = torch.arange(t, device=hist.device)
        last = (obs * ticks).amax(-1)
        state = hist.gather(2, last[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        origin = state[..., :2] / 10
        age = ((ticks - t + 1) / 10).expand(b, a, t)[..., None]
        features = torch.cat(
            (hist[..., :2] / 10 - origin[:, :, None], hist[..., 2:4] / 10, hist[..., 4:], age), -1
        )
        x = self.history(features).flatten(0, 1)
        for block in self.history_blocks:
            x = block(x, obs.flatten(0, 1))
        d = x.size(-1)
        x = x.reshape(b, a, t, d)
        actors = x.gather(2, last[..., None, None].expand(-1, -1, 1, d)).squeeze(2)
        actors = (
            actors
            + self.actor_type(scene["actor_type"])
            + self.pose(torch.cat((origin, state[..., 4:]), -1))
        )
        actors = actors + self.motion(
            torch.cat((state[..., 2:4] / 10, ((last + 1 - t) / 10)[..., None]), -1)
        )

        group = obs.unflatten(-1, (10, 5))
        chunks = (x.unflatten(2, (10, 5)) * group[..., None]).sum(3) / group.sum(
            -1, keepdim=True
        ).clamp_min(1)
        if hasattr(self, "chunk_meta"):
            owner = self.actor_type(scene["actor_type"]) + self.pose(torch.cat((origin, state[..., 4:]), -1))
            centers = torch.arange(10, device=x.device, dtype=x.dtype).expand_as(group[..., 0]) / 9
            metadata = torch.stack((centers, group.sum(-1).to(x.dtype) / 5), -1)
            chunks = chunks + owner[:, :, None] + self.chunk_meta(metadata)
        lanes = scene["lanes"] / 10
        visible = scene["lane_valid"]
        lanes = lanes.masked_fill(~visible[..., None], 0.0)
        geometry = scene["map_geometry"].masked_fill(~visible[..., None], 0.0)
        center = (lanes[..., :2] + lanes[..., 2:]) * 0.5
        maps = self.map_embed(
            torch.cat((center, lanes[..., 2:] - lanes[..., :2], geometry), -1)
        ) + self.lane_type(scene["lane_type"])
        for block in self.map_blocks:
            maps = block(maps, visible)
        bias = -torch.cdist(origin.float(), center.float()).square() / 2
        track = getattr(self, "track_scene_updates", False)
        if track:
            self.scene_updates = []
        for block in tuple(self.scene_blocks) * (4 // len(self.scene_blocks)):
            updated = block(actors, active, maps, visible, bias)
            if track:
                before = actors[active].float()
                after = updated[active].float()
                self.scene_updates.append((after - before).norm() / before.norm().clamp_min(1e-6))
            actors = updated
        context = torch.cat((actors, maps, chunks.flatten(1, 2)), 1)
        valid = torch.cat((active, visible, group.any(-1).flatten(1)), 1)
        q = actors[:, None] + self.world[None, :, None]

        for block in self.proposal_blocks:
            q = q + block.dropout(
                block.cross(block.norm_cross(q).reshape(b, -1, d), block.cross.memory(context), valid)
            ).reshape_as(q)
            n = block.norm_self(q).reshape(-1, a, d)
            mask = active[:, None].expand(b, 6, a).reshape(-1, a)
            q = q + block.dropout(block.self_attn(n, block.self_attn.memory(n), mask)).reshape_as(q)
            q = q + block.dropout(block.ff(block.norm_ff(q)))
        if hasattr(self, "mode_attention"):
            by_actor = self.mode_norm(q.transpose(1, 2).reshape(b * a, 6, d))
            update = self.mode_attention(by_actor, self.mode_attention.memory(by_actor))
            q = q + update.reshape(b, a, 6, d).transpose(1, 2)
        start = origin[:, None, :, None].expand(-1, 6, -1, -1, -1)
        delta = self.propose(q).unflatten(-1, (6, 2)) + state[:, None, :, None, 2:4] / 10
        base = start + delta.float().cumsum(-2)
        cond = q[..., None, :] + self.knot
        kv = [block.map.memory(maps) for block in self.future_blocks]
        anchor_bias = -torch.cdist(base.flatten(1, 3).float(), center.float()).square() * 0.5
        dynamic = (active & scene["scored"]) if self.scored_context else active
        return base, cond, start, dynamic, kv, visible, anchor_bias

    def correction(self, r, t, base, cond, active, kv, valid, bias):
        z = self.field_embed(torch.cat((r, base), -1)) + cond
        t = t.reshape(-1)
        emb = self.time(torch.stack((t, torch.sin(torch.pi * t), torch.cos(torch.pi * t)), -1))
        condition = cond.mean(-2) + emb[:, None, None]
        for block, memory in zip(self.future_blocks, kv):
            z = block(z, condition, active, memory, valid, bias)
        return self.velocity(z).float()

    def field(self, r, t, base, cond, active, kv, valid, bias):
        h = self.correction(r, t, base, cond, active, kv, valid, bias)
        if self.direct_velocity:
            return h
        t = t.view(-1, 1, 1, 1, 1)
        var = (1 - t).square() + (0.25 * t).square()
        return ((0.25**2 * t - (1 - t)) / var) * r + 0.25 * h / var.sqrt()

    def rollout(self, encoded, noise, lanes=None):
        base, cond, start, active, kv, valid, bias = encoded
        r = noise if self.variant == "flow" else torch.zeros_like(base)
        n = 1 if self.variant == "direct" else 4
        for i in range(n):
            t = base.new_full((len(base),), i / n)
            f = self.field if self.variant == "flow" else self.correction
            velocity = f(r, t, base, cond, active, kv, valid, bias)
            if getattr(self, "refresh_map", False) and n > 1 and i == getattr(self, "refresh_after", n // 2):
                remaining = 1 - i / n if self.variant == "flow" else 1 / n
                estimate = base + (r + remaining * velocity) * self.residual_scale
                centers = (lanes[..., :2] + lanes[..., 2:]) / 20
                bias = -0.5 * torch.cdist(estimate.flatten(1, 3).float(), centers.float()).square()
            r = r + velocity / n
        return self.curve(base + r * self.residual_scale, start, cond)

    def forward(self, scene, noise):
        encoded = self.encode(scene)
        xy = self.rollout(encoded, noise, scene["lanes"])
        p = self.logits(xy, encoded[2], encoded[1], scene["scored"]).softmax(-1)
        return (10 * xy).masked_fill(~scene["observed"].any(-1)[:, None, :, None, None], 0.0), p

    def loss(self, scene, future, valid, phase, rollout_rng, temperature=0.1, terminal_weight=1.0):
        encoded = self.encode(scene)
        base, cond, start, active, kv, map_valid, bias = encoded
        mask = valid & scene["scored"][..., None] & active[..., None]
        target = future.masked_fill(~mask[..., None], 0.0) / 10
        coarse = self.curve(base, start, cond)
        ade, fde = world_errors(coarse, target, mask)
        cost = ade + fde
        weights = (-cost.detach() / temperature).softmax(1)
        prop = (weights * cost).sum(1).mean()
        fm = base.new_zeros(())
        if phase != "proposal" and self.variant == "flow":
            idx = torch.multinomial(weights, 1, generator=self.fm_rng).squeeze(1)
            row = torch.arange(len(idx), device=idx.device)
            chosen = base[row, idx][:, None].detach()
            resid = (target[:, None, :, 9::10] - chosen) / self.residual_scale
            known = mask[:, None, :, 9::10, None]
            eps = torch.randn(chosen.shape, device=chosen.device, dtype=chosen.dtype, generator=self.fm_rng)
            t = torch.rand(len(idx), device=idx.device, generator=self.fm_rng)
            r = torch.where(known, torch.lerp(eps, resid, t[:, None, None, None, None]), eps)
            anchor = bias.unflatten(1, (6, base.size(2) * 6))[row, idx]
            velocity = self.field(r, t, chosen, cond[row, idx][:, None], active, kv, map_valid, anchor)
            err = (velocity - resid + eps).square().mean(-1, keepdim=True)
            fm = ((err * known).sum((1, 2, 3, 4)) / known.sum((1, 2, 3, 4)).clamp_min(1)).mean()
        xy = coarse
        if phase == "joint" or (phase == "flow" and self.variant != "flow"):
            eps = torch.randn(base.shape, device=base.device, generator=rollout_rng)
            xy = self.rollout(encoded, eps, scene["lanes"])
        final_ade, final = world_errors(xy, target, mask)
        end = final.min(1).values.mean()
        score = F.cross_entropy(
            self.logits(xy.detach(), start.detach(), cond.detach(), scene["scored"]),
            final.detach().argmin(1),
        )
        loss = prop + fm + score
        if xy is not coarse:
            terminal = end
            if self.actor_aux_weight:
                last = (mask * torch.arange(mask.size(-1), device=mask.device)).amax(-1)
                gather = last[:, None, :, None, None].expand(-1, xy.size(1), -1, 1, 2)
                predicted_end = xy.gather(3, gather).squeeze(3)
                true_end = target.gather(2, last[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
                labeled = mask.any(-1)
                actor_error = (predicted_end - true_end[:, None]).norm(dim=-1).amin(1)
                actor_oracle = ((actor_error * labeled).sum(1) / labeled.sum(1).clamp_min(1)).mean()
                terminal = (end + self.actor_aux_weight * actor_oracle) / (1 + self.actor_aux_weight)
            loss = loss + terminal_weight * terminal
        winner_ade = final_ade.gather(1, final.argmin(1, keepdim=True)).mean()
        loss = loss + self.ade_weight * winner_ade
        return dict(loss=loss, proposal=prop, flow=fm, score=score, terminal=end, ade_at_winner=winner_ade)
