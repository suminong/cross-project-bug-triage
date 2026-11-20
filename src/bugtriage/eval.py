"""Retrieval evaluation shared by every experiment.

Protocol (the same for all models):
1. Score each query against every report in its project.
2. Mask the query itself; with pool="past", also mask every report filed at or after the query.
3. Rank = 1 + number of candidates scoring above the best gold. Recall@k = share of ranks <= k.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer

from .data import Project


def evaluate_ranks(score_fn, project: Project, queries, pool: str = "past", chunk: int = 256) -> pd.Series:
    """Return query issue_id -> rank of its best gold. score_fn(row_positions) -> (len, n_reports) array."""
    bugs = project.bugs
    pos = pd.Series(np.arange(len(bugs)), index=bugs["issue_id"].values)
    ts = project.created_ns()
    out = {}
    for i in range(0, len(queries), chunk):
        qids = queries[i:i + chunk]
        qpos = pos.loc[qids].values
        S = np.asarray(score_fn(qpos), dtype=np.float32)
        for row, q, qp in zip(S, qids, qpos):
            row = row.copy()
            row[qp] = -np.inf
            if pool == "past":
                row[ts >= ts[qp]] = -np.inf
            best = row[pos.loc[list(project.gold[q])].values].max()
            if np.isfinite(best):
                out[q] = 1 + int((row > best).sum())
    return pd.Series(out, dtype="int64")


def metrics(ranks: pd.Series, ks=(1, 5, 10)) -> dict:
    r = ranks.values
    out = {f"R@{k}": float((r <= k).mean()) for k in ks}
    out["MRR"] = float((1.0 / r).mean())
    out["n"] = int(len(r))
    return out


def boot_ci(ranks: pd.Series, k: int = 10, B: int = 2000, seed: int = 42):
    """Recall@k with a 95% bootstrap CI over queries: (mean, low, high)."""
    hits = (ranks.values <= k).astype(np.float32)
    idx = np.random.default_rng(seed).integers(0, len(hits), size=(B, len(hits)))
    m = hits[idx].mean(axis=1)
    return float(hits.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_boot(r_before: pd.Series, r_after: pd.Series, k: int = 10, B: int = 2000, seed: int = 42):
    """Change in Recall@k with a 95% paired bootstrap CI (same queries resampled for both)."""
    common = r_before.index.intersection(r_after.index)
    diff = ((r_after.loc[common].values <= k).astype(np.float32)
            - (r_before.loc[common].values <= k).astype(np.float32))
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(B, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------- scorers

class BM25:
    """Vectorized Okapi BM25 over a sparse term matrix; each document is also used as a query."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b\w\w+\b")
        tf = vec.fit_transform(texts).astype(np.float32).tocoo()
        n_docs, n_terms = tf.shape
        df = np.bincount(tf.col, minlength=n_terms)
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.bincount(tf.row, weights=tf.data, minlength=n_docs)
        norm = k1 * (1 - b + b * dl / max(dl.mean(), 1e-9))
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.Q = sp.csr_matrix((np.ones_like(tf.data), (tf.row, tf.col)), shape=tf.shape)

    def __call__(self, qpos):
        return (self.Q[qpos] @ self.W.T).toarray()


def encode(model, texts: list[str], batch_size: int = 256) -> torch.Tensor:
    """L2-normalized embeddings on the model's device."""
    return model.encode(texts, batch_size=batch_size, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=False).float()


def dense_scorer(E: torch.Tensor):
    return lambda qpos: (E[torch.as_tensor(qpos, device=E.device)] @ E.T).cpu().numpy()


def flips(r_before: pd.Series, r_after: pd.Series, k: int = 10) -> dict:
    """Count queries whose top-k hit status changed between two models on the same queries.

    A Recall@k change of a few points on ~250 queries is only a handful of queries; this
    makes that visible (gained = miss -> hit, lost = hit -> miss).
    """
    common = r_before.index.intersection(r_after.index)
    hb = r_before.loc[common].values <= k
    ha = r_after.loc[common].values <= k
    return dict(n=int(len(common)), gained=int((~hb & ha).sum()), lost=int((hb & ~ha).sum()),
                net=int((~hb & ha).sum() - (hb & ~ha).sum()))
