"""Text embeddings from a Transformer, written from scratch for readability.

An embedding model turns a text into one vector. The Transformer gives one
vector per token; mean pooling averages them (ignoring padding) into a
single vector, which is then scaled to length 1 so that a dot product
between two embeddings is their cosine similarity.
"""

import torch
import torch.nn.functional as F


def mean_pool(token_embeddings, attention_mask):
    """Average the token vectors of each text, ignoring padding.

    token_embeddings: (batch, tokens, dim)
    attention_mask:   (batch, tokens), 1 for real tokens and 0 for padding
    """
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def encode(model, tokenizer, texts, batch_size=64, max_length=256):
    """Embed a list of texts with a Hugging Face encoder. Returns unit vectors on the CPU."""
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(model.device)
        hidden = model(**batch).last_hidden_state
        out.append(F.normalize(mean_pool(hidden, batch["attention_mask"]), dim=-1).cpu())
    return torch.cat(out)


def truncate(embeddings, dim):
    """Keep the first `dim` numbers of each embedding and rescale to length 1.

    This is how a Matryoshka embedding is shortened. For a model that was
    not trained for it, the same operation still runs, but nothing promised
    that the first numbers carry the most information.
    """
    return F.normalize(embeddings[:, :dim], dim=-1)
