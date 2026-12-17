# llm-concepts

Hands-on notebooks for **From Scratch to Scale**, my Medium series on how large language models work and why they are expensive to run. Each post builds one idea from scratch in PyTorch, checks it against a reference implementation, and measures it.

![From Scratch to Scale, Part 1: Attention](part1_attention.png)

## Posts and notebooks

| Part | Post | Notebook |
| --- | --- | --- |
| 1 | [Attention, and Why Transformers Are Expensive](https://medium.com/@zelihaguven/attention-and-why-transformers-are-expensive-c19edf1155dc) | [`01_transformer_attention.ipynb`](notebooks/architecture/01_transformer_attention.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/01_transformer_attention.ipynb) |
| 2 | [The KV-Cache and Latent Attention](https://medium.com/@zelihaguven/the-kv-cache-and-latent-attention-a13b3c209698) | [`02_kv_cache.ipynb`](notebooks/architecture/02_kv_cache.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/02_kv_cache.ipynb) |
| 3 | Mixture of Experts *(planned)* | |

Later parts will move from model architecture to embeddings (GTEs, Matryoshka Representation Learning) and retrieval (query expansion, RAG Fusion).

### Further reading

- [Seeing Through Someone Else's Eyes: Multi-Agent Deformable Attention](https://medium.com/@zelihaguven/seeing-through-someone-elses-eyes-multi-agent-deformable-attention-dde421d29310): a From Scratch to Scale post on cooperative perception, based on the CoST paper (ICCV 2025). It explains the method from the paper and has no notebook.

## What Part 1 covers

- Scaled dot-product attention in about 20 lines, verified against `torch.nn.functional.scaled_dot_product_attention`
- Why scores are divided by √d, measured on random vectors
- The causal mask and multi-head attention, verified against `nn.MultiheadAttention`
- Inside GPT-2 small: the one head that links "it" to "animal", and the attention sink on the first token
- The quadratic cost of attention: time and memory against sequence length

## What Part 2 covers

- A KV-cache and a one-token `forward_step`, verified against a full causal forward pass
- The same check on GPT-2 small with `use_cache=True` and `use_cache=False`
- Time per generated token with and without the cache, and the size of the cache itself
- Latent attention (the core of DeepSeek-V2's MLA): verified to equal normal attention without compression, then measured for cache size, output error and step time

## Running the notebooks

The easiest way is the **Open in Colab** button: the first cell clones this repo, so nothing needs to be installed.

To run locally (everything runs on a CPU):

```bash
git clone https://github.com/zelihaguven/llm-concepts.git
cd llm-concepts
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

GPT-2 small (about 500 MB) is downloaded from Hugging Face the first time a notebook runs. Figures are saved to `figures/`.

## Repository layout

```
llm-concepts/
├── src/
│   ├── attention.py          # attention, causal mask, multi-head attention
│   ├── kv_cache.py           # KV-cache and its size formula
│   └── latent_attention.py   # latent attention (MLA core)
├── notebooks/
│   └── architecture/         # one notebook per post
├── part1_attention.png       # cover image used above
├── figures/                  # created when the notebooks run
└── requirements.txt
```

## Feedback

I'm a computer engineering student learning these topics in public. If you spot a mistake or have a suggestion, please open an issue.

## License

[MIT](LICENSE)
