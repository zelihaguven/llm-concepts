"""Latent attention: cache one small latent vector per token instead of K and V.

This is the core idea of Multi-head Latent Attention (MLA) from DeepSeek-V2,
without its extra parts (decoupled rotary keys, query compression, and
absorbing the up-projections into other matrices). Each token is projected
down to a d_latent vector, and only that vector is cached. Keys and values
are rebuilt from it with two up-projections when attention needs them.
"""

import torch
import torch.nn as nn

from .attention import scaled_dot_product_attention


class LatentCache:
    """Stores the latent vectors of past tokens, shape (batch, seq, d_latent)."""

    def __init__(self):
        self.c = None

    def append(self, c_new):
        self.c = c_new if self.c is None else torch.cat([self.c, c_new], dim=-2)
        return self.c

    def __len__(self):
        return 0 if self.c is None else self.c.size(-2)

    def nbytes(self):
        return 0 if self.c is None else self.c.numel() * self.c.element_size()


class LatentAttention(nn.Module):
    """Multi-head attention whose keys and values come from a shared latent."""

    def __init__(self, d_model, n_heads, d_latent):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_latent = d_latent

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, d_latent, bias=False)   # compress
        self.k_up = nn.Linear(d_latent, d_model, bias=False)      # rebuild keys
        self.v_up = nn.Linear(d_latent, d_model, bias=False)      # rebuild values
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x):
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x):
        batch, _, seq, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, seq, self.d_model)

    def _attend(self, x_q, c, mask=None):
        q = self._split_heads(self.q_proj(x_q))
        k = self._split_heads(self.k_up(c))
        v = self._split_heads(self.v_up(c))
        out, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        return self.out_proj(self._merge_heads(out)), weights

    def forward(self, x, mask=None):
        """x: (batch, seq, d_model). Returns (output, weights per head)."""
        return self._attend(x, self.kv_down(x), mask=mask)

    def forward_step(self, x_t, cache):
        """One new token; only its latent vector is added to the cache."""
        c = cache.append(self.kv_down(x_t))
        return self._attend(x_t, c)

    @classmethod
    def from_mha(cls, mha, d_latent):
        """Build a latent version of a MultiHeadAttention without training.

        K and V are both linear in x: [K | V] = x [W_k^T | W_v^T]. The best
        rank-d_latent approximation of that (d_model x 2*d_model) matrix,
        from its SVD, gives the down- and up-projections. With
        d_latent = d_model the approximation is exact, so the output must
        match the original module.
        """
        d_model = mha.d_model
        if not 1 <= d_latent <= d_model:
            raise ValueError("d_latent must be between 1 and d_model")
        latent = cls(d_model, mha.n_heads, d_latent)
        with torch.no_grad():
            w = torch.cat([mha.k_proj.weight.T, mha.v_proj.weight.T], dim=1)
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            down = u[:, :d_latent] * s[:d_latent]        # (d_model, d_latent)
            up = vh[:d_latent]                           # (d_latent, 2*d_model)
            latent.kv_down.weight.copy_(down.T)
            latent.k_up.weight.copy_(up[:, :d_model].T)
            latent.v_up.weight.copy_(up[:, d_model:].T)
            latent.q_proj.weight.copy_(mha.q_proj.weight)
            latent.out_proj.weight.copy_(mha.out_proj.weight)
        return latent
