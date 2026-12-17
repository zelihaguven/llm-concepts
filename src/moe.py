"""Mixture of Experts, written from scratch for readability.

A Mixture of Experts (MoE) layer replaces one feed-forward network with
several smaller ones ("experts") and a router. For every token, the router
picks the top-k experts, and only those run. The layer has the parameters
of all experts, but each token only pays for k of them.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """One feed-forward network in the SwiGLU style used by Mixtral:
    out = W2( silu(W1 x) * (W3 x) )
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)   # gate
        self.w3 = nn.Linear(d_model, d_ff, bias=False)   # up
        self.w2 = nn.Linear(d_ff, d_model, bias=False)   # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoELayer(nn.Module):
    """Top-k routed Mixture of Experts.

    Routing follows Mixtral: softmax over all experts, keep the top k,
    then renormalise those k weights so they sum to 1.
    """

    def __init__(self, d_model, d_ff, n_experts, top_k):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d_model, d_ff) for _ in range(n_experts))

    def route(self, x):
        """x: (tokens, d_model). Returns router logits, top-k weights and indices."""
        logits = self.router(x)                                  # (tokens, n_experts)
        probs = torch.softmax(logits, dim=-1)
        weights, idx = torch.topk(probs, self.top_k, dim=-1)     # (tokens, top_k)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights, idx

    def forward(self, x):
        """x: (batch, seq, d_model). Returns (output, router logits per token)."""
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        logits, weights, idx = self.route(x)

        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token_pos, slot = torch.where(idx == e)              # tokens sent to expert e
            if token_pos.numel() == 0:
                continue
            y = expert(x[token_pos]) * weights[token_pos, slot, None]
            out.index_add_(0, token_pos, y)
        return out.reshape(shape), logits


def load_balancing_loss(router_logits, top_k):
    """Auxiliary loss from the Switch Transformer, as used by Mixtral.

    n_experts * sum_i f_i * P_i, where f_i is the fraction of routing slots
    that went to expert i and P_i is the average router probability for
    expert i. It equals 1 when routing is perfectly even and grows when a few
    experts take most of the tokens.
    """
    n_experts = router_logits.size(-1)
    probs = torch.softmax(router_logits, dim=-1)
    _, idx = torch.topk(probs, top_k, dim=-1)
    f = F.one_hot(idx, n_experts).float().sum(dim=1).mean(dim=0) / top_k
    p = probs.mean(dim=0)
    return n_experts * torch.sum(f * p)
