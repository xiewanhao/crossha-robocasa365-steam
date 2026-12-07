"""C8 field queries for a bound hinge. All points use the same metric base frame."""
import torch
from torch import nn
from torch.nn import functional as F

FIELDS = ("angle", "axis_xy_point", "axis")
VARIANTS = ("full", "no_ca1", "no_ca2", "no_self", "pooled_mlp")


class BridgeBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ca1, self.ca2, self.sa = [nn.MultiheadAttention(width, 4, batch_first=True)
                                       for _ in range(3)]
        self.gate = nn.Parameter(torch.zeros(()))
        self.mix = nn.Sequential(nn.Linear(width * 3, width * 2), nn.GELU(),
                                 nn.Linear(width * 2, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, q, context, points, variant):
        a = torch.zeros_like(q) if variant == "no_ca1" else self.ca1(q, context, context, need_weights=False)[0] * (1 if variant == "no_gate" else self.gate.tanh())
        b = torch.zeros_like(q) if variant == "no_ca2" else self.ca2(q, points, points, need_weights=False)[0]
        c = torch.zeros_like(q) if variant == "no_self" else self.sa(q, q, q, need_weights=False)[0]
        return self.norm(q + self.mix(torch.cat((a, b, c), -1)))


class FieldHead(nn.Module):
    def __init__(self, context_width, variant="full", width=32):
        super().__init__()
        if variant not in (*VARIANTS, "no_gate"):
            raise ValueError(variant)
        self.variant = variant
        self.queries = nn.Parameter(torch.randn(3, width) * .1)
        self.point = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.context = nn.Linear(context_width, width)
        if variant == "pooled_mlp":
            self.pool = nn.Sequential(nn.Linear(width * 3, 128), nn.GELU(), nn.Linear(128, width))
        else:
            self.blocks = nn.ModuleList(BridgeBlock(width) for _ in range(2))
        self.out = nn.Linear(width, 3)

    def forward(self, xyz, context, fields=FIELDS, *, query_offset=None):
        indices = [FIELDS.index(f) for f in fields]
        q = self.queries[indices].unsqueeze(0).expand(xyz.shape[0], -1, -1)
        if query_offset is not None:
            q = q + query_offset[:, None, :]
        points, context = self.point(xyz * 4), self.context(context)
        if self.variant == "pooled_mlp":
            pool = torch.cat((points.mean(1), context.mean(1)), -1)
            q = self.pool(torch.cat((q, pool[:, None].expand(-1, len(indices), -1)), -1))
        else:
            for block in self.blocks:
                q = block(q, context, points, self.variant)
        y = self.out(q)
        result = {}
        for i, field in enumerate(fields):
            v = y[:, i]
            if field == "axis":
                result[field] = F.normalize(v, dim=-1)
            elif field == "angle":
                result[field] = v[:, 0]
            else:
                result[field] = v[:, :2] / 4
        return result
