# =============================================================================
# EXCERPT — illustrative only. This is the core VisionMoE forward pass.
# The complete, runnable implementation (data streaming, feature caching,
# training loop, evaluation, tests) lives in a private repository.
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A lightweight bottleneck adapter (one specialised expert)."""
    def __init__(self, dim, bottleneck=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x):
        return self.net(x)


class VisionMoE(nn.Module):
    """Router + 3 experts + gated fusion + fixed-vocabulary answer head.

    Operates on a *frozen* SmolVLM feature cached once per sample, so training
    is near-instant. Gradients flow answer_head <- fused <- experts <- feature.
    """
    def __init__(self, dim, num_answers, bottleneck=128, num_experts=3):
        super().__init__()
        self.router = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_experts))
        self.experts = nn.ModuleList([Expert(dim, bottleneck) for _ in range(num_experts)])
        self.gate = nn.Sequential(nn.Linear(dim * 2, 1), nn.Sigmoid())
        self.answer_head = nn.Linear(dim, num_answers)

    def forward(self, x):
        router_logits = self.router(x)
        probs = F.softmax(router_logits, dim=-1)                    # P(expert)

        expert_out = torch.stack([e(x) for e in self.experts], 1)   # (B, E, D)
        mixture = (expert_out * probs.unsqueeze(-1)).sum(1)          # weighted mix

        gate = self.gate(torch.cat([x, mixture], dim=-1))           # trainable gate
        fused = x + gate * mixture                                  # gated residual

        return self.answer_head(fused), router_logits, probs
