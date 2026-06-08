"""VisionMoE model and the shared-adapter baseline.

Both operate on the frozen SmolVLM feature (D,) cached ahead of time. VisionMoE
routes each feature through a learned soft mixture of three experts and a gated
residual before a fixed-vocabulary answer head; the baseline uses a single
adapter for all tasks, matched in per-expert capacity so the comparison is fair.

Design note: this is **fixed-vocabulary VQA (classification)** -- answers come
from a train-built vocabulary, which is the standard VQA-accuracy setting and the
only design that both fits a T4 and lets expert adaptation provably influence the
answer (gradients flow answer_head <- fused <- experts <- feature).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_EXPERTS = 3


class Expert(nn.Module):
    """A lightweight bottleneck adapter (one expert / the shared adapter)."""

    def __init__(self, dim: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisionMoE(nn.Module):
    """Router + 3 experts + gated fusion + fixed-vocab answer head."""

    def __init__(self, dim: int, num_answers: int, bottleneck: int = 128,
                 num_experts: int = NUM_EXPERTS) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_experts))
        self.experts = nn.ModuleList([Expert(dim, bottleneck) for _ in range(num_experts)])
        self.gate = nn.Sequential(nn.Linear(dim * 2, 1), nn.Sigmoid())
        self.answer_head = nn.Linear(dim, num_answers)

    def forward(self, x: torch.Tensor):
        """Return (answer_logits, router_logits, router_probs)."""
        # TODO: route x through the router to get expert probabilities,
        # compute a weighted mixture of all experts' outputs, blend it back
        # into x with a learned gate, then pass through the answer head.
        # See the public showcase repo for an illustrative excerpt.
        raise NotImplementedError


class SharedAdapter(nn.Module):
    """Single-adapter baseline: one Expert for every task, no routing."""

    def __init__(self, dim: int, num_answers: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.adapter = Expert(dim, bottleneck)
        self.answer_head = nn.Linear(dim, num_answers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: pass x through the single adapter with a residual connection,
        # then through the answer head.
        raise NotImplementedError


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
