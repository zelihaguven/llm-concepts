"""Retrieval building blocks, written from scratch for readability.

- BM25: classic keyword search (the Okapi variant used by rank_bm25).
- Reciprocal Rank Fusion (RRF): merge several ranked lists into one.
- Recall@k and nDCG@k: how good a ranking is, given the relevant documents.
"""

import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"\w+")


def tokenize(text):
    """Lowercase and split into words."""
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over a list of tokenized documents.

    score(q, d) = sum over query words w of
        idf(w) * tf(w, d) * (k1 + 1) / (tf(w, d) + k1 * (1 - b + b * |d| / avgdl))

    idf(w) = log((N - n(w) + 0.5) / (n(w) + 0.5)). Words that appear in more
    than half the documents get a negative idf; like rank_bm25, we replace
    those with a small positive floor (epsilon times the average idf).
    """

    def __init__(self, corpus_tokens, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b = k1, b
        self.doc_len = np.array([len(d) for d in corpus_tokens], dtype=float)
        self.avgdl = self.doc_len.mean()
        self.n_docs = len(corpus_tokens)

        # Inverted index: word -> (document ids, term frequencies)
        postings = {}
        for doc_id, tokens in enumerate(corpus_tokens):
            for word, tf in Counter(tokens).items():
                postings.setdefault(word, ([], []))
                postings[word][0].append(doc_id)
                postings[word][1].append(tf)
        self.postings = {w: (np.array(ids), np.array(tfs, dtype=float)) for w, (ids, tfs) in postings.items()}

        idf = {w: math.log(self.n_docs - len(ids) + 0.5) - math.log(len(ids) + 0.5)
               for w, (ids, _) in self.postings.items()}
        floor = epsilon * sum(idf.values()) / len(idf)
        self.idf = {w: (v if v >= 0 else floor) for w, v in idf.items()}

    def get_scores(self, query_tokens, weights=None):
        """BM25 score of every document. Optional per-word weights (for query expansion)."""
        scores = np.zeros(self.n_docs)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for i, word in enumerate(query_tokens):
            if word not in self.postings:
                continue
            ids, tfs = self.postings[word]
            w = 1.0 if weights is None else weights[i]
            scores[ids] += w * self.idf[word] * tfs * (self.k1 + 1) / (tfs + norm[ids])
        return scores


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion.

    rankings: list of ranked lists of document ids (best first).
    Each document gets sum over lists of 1 / (k + rank), with rank starting at 1.
    Returns document ids sorted by fused score, best first.
    """
    fused = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)


def recall_at_k(ranking, relevant, k):
    """Share of the relevant documents that appear in the top k."""
    return len(set(ranking[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranking, relevant, k):
    """nDCG@k with binary relevance."""
    dcg = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ranking[:k]) if doc in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


STOPWORDS = set("""a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had has
have having he her here hers him his how i if in into is it its itself just me more most my no nor not now
of off on once only or other our out over own same she should so some such than that the their them then
there these they this those through to too under until up very was we were what when where which while who
whom why will with would you your""".split())


def rm3_expand(bm25, corpus_tokens, query_tokens, fb_docs=10, fb_terms=10, original_weight=0.5):
    """Pseudo-relevance feedback query expansion (an RM3-style variant).

    1. Search with the original query and assume the top `fb_docs` are relevant.
    2. Score every word in those documents by how often it appears in them,
       weighted by each document's BM25 score.
    3. Add the `fb_terms` best new words to the query. The original words share
       `original_weight` of the total weight and the new words share the rest.
    Returns (words, weights) to pass to BM25.get_scores.
    """
    scores = bm25.get_scores(query_tokens)
    top = np.argsort(-scores)[:fb_docs]
    total = scores[top].sum()
    doc_w = scores[top] / total if total > 0 else np.full(len(top), 1.0 / len(top))
    term_w = Counter()
    for d, w in zip(top, doc_w):
        tokens = corpus_tokens[d]
        for word, tf in Counter(tokens).items():
            if word in STOPWORDS or word.isdigit() or len(word) < 3:
                continue
            term_w[word] += w * tf / len(tokens)
    original = list(dict.fromkeys(query_tokens))
    new = [w for w, _ in term_w.most_common() if w not in original][:fb_terms]
    total_new = sum(term_w[w] for w in new) or 1.0
    words = original + new
    weights = [original_weight / len(original)] * len(original) + \
              [(1 - original_weight) * term_w[w] / total_new for w in new]
    return words, weights
