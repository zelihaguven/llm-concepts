"""A minimal key-value cache for autoregressive generation.

While a model generates text, the keys and values of earlier tokens never
change. Instead of recomputing them for every new token, we store them
here and only compute the key and value of the newest token.
"""


import torch


class KVCache:
    """Stores keys and values of past tokens for one attention layer.

    Tensors have shape (batch, n_heads, seq, d_head); new tokens are
    appended along the sequence dimension.
    """

    def __init__(self):
        self.k = None
        self.v = None

    def append(self, k_new, v_new):
        """Add the newest keys/values and return everything stored so far."""
        if self.k is None:
            self.k, self.v = k_new, v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=-2)
            self.v = torch.cat([self.v, v_new], dim=-2)
        return self.k, self.v

    def __len__(self):
        return 0 if self.k is None else self.k.size(-2)

    def nbytes(self):
        if self.k is None:
            return 0
        return self.k.numel() * self.k.element_size() * 2


def kv_cache_bytes(n_layers, n_heads, seq_len, d_head, bytes_per_value=4, batch=1):
    """Size of a full KV-cache: 2 (K and V) x layers x heads x seq x d_head x bytes."""
    return 2 * n_layers * n_heads * seq_len * d_head * bytes_per_value * batch
