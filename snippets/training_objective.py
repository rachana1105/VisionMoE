# =============================================================================
# EXCERPT — illustrative only. The joint training objective.
# Full training/eval loop with early stopping is in the private repository.
# =============================================================================
import torch.nn.functional as F

# L = L_answer + 0.30 * L_router + 0.05 * L_balance
def visionmoe_loss(logits, router_logits, probs, y, task,
                   lambda_router=0.30, lambda_balance=0.05, num_experts=3):
    answer_loss = F.cross_entropy(logits, y)               # fixed-vocab VQA
    router_loss = F.cross_entropy(router_logits, task)     # supervised routing
    mean_usage = probs.mean(dim=0)                         # batch-avg per expert
    balance_loss = ((mean_usage - 1 / num_experts) ** 2).sum()   # anti-collapse
    return answer_loss + lambda_router * router_loss + lambda_balance * balance_loss
