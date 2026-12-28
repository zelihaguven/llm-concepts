# From Scratch to Scale

Hands-on notebooks for my Medium series on how large language models work and why they are expensive to run. Every part follows the same three steps:

1. **Build it** from scratch in PyTorch.
2. **Check it** against a reference: PyTorch, GPT-2, Mixtral, `sentence-transformers` or `rank_bm25`.
3. **Measure it**: time, memory and quality.

<p align="center">
  <a href="#posts-and-notebooks"><img src="assets/cover.webp" width="32%" alt="From Scratch to Scale: a series on how large language models work"></a>
  <a href="https://medium.com/@zelihaguven/attention-and-why-transformers-are-expensive-c19edf1155dc"><img src="assets/part1_attention.webp" width="32%" alt="Part 1, Attention: double the input, four times the work"></a>
  <a href="https://medium.com/@zelihaguven/the-kv-cache-and-latent-attention-a13b3c209698"><img src="assets/part2_kv_cache.webp" width="32%" alt="Part 2, KV-cache: the cache that outgrows the model"></a>
  <a href="https://medium.com/@zelihaguven/mixture-of-experts-b8a12addc557"><img src="assets/part3_mixture_of_experts.webp" width="32%" alt="Part 3, Mixture of Experts: stores 46.7B, uses 12.9B"></a>
  <a href="https://medium.com/@zelihaguven/embeddings-how-small-can-a-meaning-get-55f0fbb65c54"><img src="assets/part4_embeddings.webp" width="32%" alt="Part 4, Embeddings: how small can a meaning get?"></a>
  <a href="https://medium.com/@zelihaguven/retrieval-keywords-embeddings-and-rag-fusion-debfd512b2d5"><img src="assets/part5_retrieval.webp" width="32%" alt="Part 5, Retrieval: the oldest method was hard to beat"></a>
</p>

<p align="center"><sub>Click a card to read the post.</sub></p>

## Posts and notebooks

| Part | Post | Notebook |
| --- | --- | --- |
| 1 | [Attention, and Why Transformers Are Expensive](https://medium.com/@zelihaguven/attention-and-why-transformers-are-expensive-c19edf1155dc) | [`01_transformer_attention.ipynb`](notebooks/architecture/01_transformer_attention.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/01_transformer_attention.ipynb) |
| 2 | [The KV-Cache and Latent Attention](https://medium.com/@zelihaguven/the-kv-cache-and-latent-attention-a13b3c209698) | [`02_kv_cache.ipynb`](notebooks/architecture/02_kv_cache.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/02_kv_cache.ipynb) |
| 3 | [Mixture of Experts](https://medium.com/@zelihaguven/mixture-of-experts-b8a12addc557) | [`03_mixture_of_experts.ipynb`](notebooks/architecture/03_mixture_of_experts.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/architecture/03_mixture_of_experts.ipynb) |
| 4 | [Embeddings: How Small Can a Meaning Get?](https://medium.com/@zelihaguven/embeddings-how-small-can-a-meaning-get-55f0fbb65c54) | [`04_embeddings_matryoshka.ipynb`](notebooks/embeddings/04_embeddings_matryoshka.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/embeddings/04_embeddings_matryoshka.ipynb) |
| 5 | [Retrieval: Keywords, Embeddings and RAG Fusion](https://medium.com/@zelihaguven/retrieval-keywords-embeddings-and-rag-fusion-debfd512b2d5) | [`05_retrieval_rag_fusion.ipynb`](notebooks/retrieval/05_retrieval_rag_fusion.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zelihaguven/llm-concepts/blob/main/notebooks/retrieval/05_retrieval_rag_fusion.ipynb) |

Parts 1 to 3 cover model architecture, Part 4 embeddings, and Part 5 retrieval.

## What each part covers

The numbers below are from my own runs. Parameter counts and memory sizes will be the same for you; timings depend on your machine.

### Part 1: Attention

**Double the input, four times the work.** One attention head took 69 ms on 2,048 tokens and 297 ms on 4,096 (free Colab CPU).

- Scaled dot-product attention in about 20 lines, verified against `torch.nn.functional.scaled_dot_product_attention`
- Why scores are divided by √d, measured on random vectors
- The causal mask and multi-head attention, verified against `nn.MultiheadAttention`
- Inside GPT-2 small: the one head that links "it" to "animal" (below), and the attention sink on the first token
- The quadratic cost of attention: time and memory against sequence length

![Attention from "it" to the earlier words in GPT-2 small, layer 4, head 3: the strongest link goes to "animal"](part1_attention.png)

### Part 2: KV-cache and latent attention

**The cache outgrows the model.** In GPT-2 small, 1,024 tokens need 75.5 MB of cache per sequence. With 7 sequences, the cache is already bigger than the 498 MB of weights.

- A KV-cache and a one-token `forward_step`, verified against a full causal forward pass
- The same check on GPT-2 small with `use_cache=True` and `use_cache=False`
- Time per generated token with and without the cache, and the size of the cache itself
- Latent attention (the core of DeepSeek-V2's MLA): verified to equal normal attention without compression, then measured for cache size, output error and step time

### Part 3: Mixture of Experts

**Stores 46.7B parameters, uses 12.9B per token.** That is Mixtral 8x7B. In our own layer, going from 2 to 32 experts gave 16× the parameters for about 1.4× the time.

- A top-k routed Mixture of Experts layer, verified against Hugging Face's Mixtral block with the same weights
- Total and active parameters, for our layer and for Mixtral 8x7B (counted without downloading it)
- Time per layer against dense layers of the same total and the same active size, and as experts are added
- Expert usage with and without a load-balancing loss

### Part 4: Embeddings and Matryoshka

**64 of 768 numbers are enough for a shortlist.** Shortlisting 100 candidates with the first 64 numbers and re-ranking them with all 768 kept 97% of the full top-10 for the Matryoshka model, and 88% for the same model trained without the Matryoshka loss.

- A sentence embedding from scratch (mean pooling and normalisation), verified against `sentence-transformers` on GTE-small
- Shortening embeddings: a Matryoshka model against the same model trained without the Matryoshka loss, on STS-B
- Index memory and search time against embedding length, and shortlist-then-rerank

### Part 5: Retrieval and RAG Fusion

**The oldest method was hard to beat.** BM25, keyword counting with no model, reached 91% of the embedding model's nDCG@10 on SciFact (300 claims):

| Method | nDCG@10 |
| --- | --- |
| Embeddings (GTE-small) | 0.719 |
| Hybrid (BM25 + embeddings, RRF) | 0.715 |
| BM25 | 0.652 |
| BM25 + RM3 | 0.562 |

- BM25 from scratch, verified against `rank_bm25`, and Reciprocal Rank Fusion
- BM25, query expansion (RM3), embeddings and a hybrid, measured on SciFact
- RAG Fusion with a small open language model rewriting each claim. It didn't help here, but it was tested on only 50 claims

## Further reading

- [Seeing Through Someone Else's Eyes: Multi-Agent Deformable Attention](https://medium.com/@zelihaguven/seeing-through-someone-elses-eyes-multi-agent-deformable-attention-dde421d29310): a From Scratch to Scale post on cooperative perception, based on the CoST paper (ICCV 2025). It explains the method from the paper and has no notebook.

## Running the notebooks

The easiest way is the **Open in Colab** button: the first cell clones this repo, so there is nothing to set up.

To run locally:

```bash
git clone https://github.com/zelihaguven/llm-concepts.git
cd llm-concepts
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

Everything runs on a CPU. Models and datasets are downloaded from Hugging Face the first time a notebook runs:

| Part | Download |
| --- | --- |
| 1, 2 | GPT-2 small, about 500 MB |
| 3 | Nothing large |
| 4 | Three small models and STS-B, about 1 GB |
| 5 | SciFact, GTE-small and Qwen2.5-0.5B-Instruct, about 1.2 GB |

Part 5 takes about half an hour on a free Colab CPU and a few minutes on a GPU, which it uses automatically. Figures are saved to `figures/`.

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
├── assets/                   # series cards used in this README
├── part1_attention.png       # Part 1 cover
├── figures/                  # created when the notebooks run
└── requirements.txt
```

## Feedback

I'm a computer engineering student learning these topics in public. If you spot a mistake or have a suggestion, please open an issue.

## License

[MIT](LICENSE)
