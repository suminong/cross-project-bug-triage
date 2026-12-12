"""Why does longer training help the source project but not other trackers? Embedding geometry.

For the zero-shot encoder and after each epoch budget of fine-tuning on the source project, this
script measures, per project:

  dup_sim    mean cosine between each query and its closest gold report
  rand_sim   mean cosine between each query and random reports of the same project
  gap        dup_sim - rand_sim (how far duplicates stand out from the crowd)
  z_gap      gap / std of the random similarities (the same, in units of spread)
  auc        share of random reports that score below the query's best gold, averaged over queries
  pair_cos   mean cosine among random reports (high = embeddings crowd into one direction)
  drift      1 - mean cosine between a report's zero-shot and fine-tuned embedding
  cka        linear CKA between zero-shot and fine-tuned embeddings of the random reports
             (1 = same geometry up to rotation and scale, lower = the space was reorganized)

Expected reading: on the source, gap and auc keep rising with epochs; on other trackers they peak
early and fall while drift keeps growing. Similarities here use random reports from the whole
project (not only earlier ones), so this is a geometry analysis, not a re-run of Recall@10.

Only the queries, their gold reports and a random sample of each project are encoded, so it runs
in about 10-15 minutes on a Colab T4 for MiniLM.

Example (Colab, GPU runtime):
    !python scripts/analyze_embeddings.py --epochs 0 1 2 4 8 16 --out results/analysis_embeddings.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bugtriage.data import load_all, sample_queries, temporal_split, train_pairs
from bugtriage.eval import encode
from bugtriage.train import DEFAULT_MODEL, finetune, load_model

MODELS = {"minilm": DEFAULT_MODEL, "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al., 2019) between two representations of the same items."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    num = np.linalg.norm(y.T @ x, "fro") ** 2
    return float(num / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))


def build_subset(project, queries, n_random: int, rng) -> dict:
    """Pick the reports to encode: queries, their golds, and a random sample of other reports."""
    ids = project.bugs["issue_id"].values
    golds = {int(q): sorted(int(g) for g in project.gold[q]) for q in queries}
    needed = set(golds) | {g for gs in golds.values() for g in gs}
    pool = np.array([i for i in ids if int(i) not in needed])
    rand = rng.choice(pool, size=min(n_random, len(pool)), replace=False).astype(int).tolist()
    subset = sorted(needed) + rand
    row = {i: k for k, i in enumerate(subset)}
    pos = pd.Series(np.arange(len(ids)), index=ids)
    all_texts = project.texts("summary+desc")
    return dict(texts=[all_texts[pos.loc[i]] for i in subset],
                q_rows=[row[q] for q in golds], gold_rows=[[row[g] for g in gs] for gs in golds.values()],
                r_rows=[row[i] for i in rand])


def geometry(z: np.ndarray, z0: np.ndarray, s: dict) -> dict:
    q, r = z[s["q_rows"]], z[s["r_rows"]]
    best = np.array([max(float(z[qi] @ z[g]) for g in gs) for qi, gs in zip(s["q_rows"], s["gold_rows"])])
    qr = q @ r.T                                   # queries x random reports
    rr = r @ r.T
    n = len(r)
    dup, rnd, sd = best.mean(), qr.mean(), qr.std()
    return dict(n_queries=len(best), dup_sim=dup, rand_sim=rnd, gap=dup - rnd, z_gap=(dup - rnd) / sd,
                auc=float((qr < best[:, None]).mean()),
                pair_cos=float((rr.sum() - np.trace(rr)) / (n * (n - 1))),
                drift=float(1 - (r * z0[s["r_rows"]]).sum(axis=1).mean()),
                cka=linear_cka(r.astype(np.float64), z0[s["r_rows"]].astype(np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--model", default="minilm", choices=sorted(MODELS))
    ap.add_argument("--train-project", default="firefox")
    ap.add_argument("--targets", nargs="+", default=["thunderbird", "spark", "vscode"])
    ap.add_argument("--epochs", nargs="+", type=int, default=[0, 1, 2, 4, 8, 16], help="0 = zero-shot")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--n-random", type=int, default=2000, help="random reports per project")
    ap.add_argument("--out", default="results/analysis_embeddings.csv")
    args = ap.parse_args()

    src = args.train_project
    names = [src] + [t for t in args.targets if t != src]
    projects = load_all(args.root, names)
    train_q, dev_q, _ = temporal_split(projects[src])
    pairs = train_pairs(projects[src], train_q)
    rng = np.random.default_rng(0)
    # Same query sets as run_curve.py: source dev queries, up to 1,000 sampled queries elsewhere
    subsets = {n: build_subset(projects[n], sample_queries(projects[n], args.max_queries,
                                                           subset=dev_q if n == src else None), args.n_random, rng)
               for n in names}

    def embed(model) -> dict:
        return {n: encode(model, s["texts"]).cpu().numpy() for n, s in subsets.items()}

    model_name = MODELS[args.model]
    base = load_model(model_name)
    z0 = embed(base)
    del base

    rows = []
    for ep in sorted(set(args.epochs)):
        t0 = time.time()
        if ep == 0:
            z = z0
        else:
            model, _ = finetune(pairs, model_name, epochs=ep, seed=args.seed)
            z = embed(model)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        for n in names:
            rows.append(dict(model=args.model, epochs=ep, project=n, role="source" if n == src else "unseen",
                             **geometry(z[n], z0[n], subsets[n])))
        print(f"epochs {ep}: done in {time.time() - t0:.0f}s")

    out = pd.DataFrame(rows).round(4)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    for col in ["gap", "auc", "drift", "cka"]:
        print(f"\n{col} by epochs:\n" + out.pivot(index="epochs", columns="project", values=col).to_string())
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
