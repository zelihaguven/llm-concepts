# llm-concepts

Hands-on notebooks for **From Scratch to Scale**, my Medium series on how large language models work and why they are expensive to run. Each post builds one idea from scratch in PyTorch, checks it against a reference implementation, and measures it.

![From Scratch to Scale, Part 1: Attention](part1_attention.png)

## Posts and notebooks

| Part | Post | Notebook |
| --- | --- | --- |
| 1 | [Attention, and Why Transformers Are Expensive](https://medium.com/@zelihaguven/attention-and-why-transformers-are-expensive-c19edf1155dc) | [`01_transformer_attention.ipynb`](notebooks/architecture/01_transformer_attention.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/01_transformer_attention.ipynb) |
| 2 | [The KV-Cache and Latent Attention](https://medium.com/@zelihaguven/the-kv-cache-and-latent-attention-a13b3c209698) | [`02_kv_cache.ipynb`](notebooks/architecture/02_kv_cache.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/02_kv_cache.ipynb) |
| 3 | [Mixture of Experts](https://medium.com/@zelihaguven/mixture-of-experts-b8a12addc557) | [`03_mixture_of_experts.ipynb`](notebooks/architecture/03_mixture_of_experts.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/03_mixture_of_experts.ipynb) |
| 4 | [Embeddings: How Small Can a Meaning Get?](https://medium.com/@zelihaguven/embeddings-how-small-can-a-meaning-get-55f0fbb65c54) | [`04_embeddings_matryoshka.ipynb`](notebooks/embeddings/04_embeddings_matryoshka.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/embeddings/04_embeddings_matryoshka.ipynb) |
| 5 | [Retrieval: Keywords, Embeddings and RAG Fusion](https://medium.com/@zelihaguven/retrieval-keywords-embeddings-and-rag-fusion-debfd512b2d5) | [`05_retrieval_rag_fusion.ipynb`](notebooks/retrieval/05_retrieval_rag_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/retrieval/05_retrieval_rag_fusion.ipynb) |

Parts 1 to 3 cover model architecture, Part 4 embeddings, and Part 5 retrieval.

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

## What Part 3 covers

- A top-k routed Mixture of Experts layer, verified against Hugging Face's Mixtral block with the same weights
- Total and active parameters, for our layer and for Mixtral 8x7B (counted without downloading it)
- Time per layer against dense layers of the same total and the same active size, and as experts are added
- Expert usage with and without a load-balancing loss

## What Part 4 covers

- A sentence embedding from scratch (mean pooling and normalisation), verified against `sentence-transformers` on GTE-small
- Shortening embeddings: a Matryoshka model against the same model trained without the Matryoshka loss, on STS-B
- Index memory and search time against embedding length, and shortlist-then-rerank

## What Part 5 covers

- BM25 from scratch, verified against `rank_bm25`, and Reciprocal Rank Fusion
- BM25, query expansion (RM3), embeddings and a hybrid, measured on SciFact
- RAG Fusion with a small open language model rewriting each claim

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

Models and datasets are downloaded from Hugging Face the first time a notebook runs (GPT-2 small is about 500 MB; Part 3 downloads nothing large). Figures are saved to `figures/`.

## Repository layout

```
llm-concepts/
├── src/
│   ├── attention.py          # attention, causal mask, multi-head attention
│   ├── kv_cache.py           # KV-cache and its size formula
│   ├── latent_attention.py   # latent attention (MLA core)
│   ├── moe.py                # Mixture of Experts layer and balancing loss
│   ├── embeddings.py         # mean pooling, encoding, Matryoshka truncation
│   └── retrieval.py          # BM25, RM3 expansion, RRF, metrics
├── notebooks/
│   ├── architecture/         # Parts 1-3
│   ├── embeddings/           # Part 4
│   └── retrieval/            # Part 5
├── part1_attention.png       # cover image used above
├── figures/                  # created when the notebooks run
└── requirements.txt
```

## Feedback

I'm a computer engineering student learning these topics in public. If you spot a mistake or have a suggestion, please open an issue.

## License

[MIT](LICENSE)
