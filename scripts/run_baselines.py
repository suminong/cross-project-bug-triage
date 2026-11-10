"""Zero-shot baselines (BM25, off-the-shelf SBERT) on every project with enough queries.

Example (Colab):
    !python scripts/run_baselines.py --out results/baselines.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from bugtriage.data import load_all, sample_queries, stats_table
from bugtriage.eval import BM25, dense_scorer, encode, evaluate_ranks, metrics
from bugtriage.train import DEFAULT_MODEL, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--text-mode", default="summary+desc", choices=["summary", "summary+desc"])
    ap.add_argument("--pool", default="past", choices=["past", "all"])
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--min-queries", type=int, default=200, help="skip projects with fewer usable queries")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/baselines.csv")
    args = ap.parse_args()

    projects = load_all(args.root)
    stats = stats_table(projects)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(Path(args.out).with_name("data_stats.csv"), index=False)
    print(stats.to_string(index=False), "\n")

    model = load_model(args.model)
    rows = []
    for name in stats.loc[stats["usable_queries"] >= args.min_queries, "project"]:
        p, t0 = projects[name], time.time()
        qs = sample_queries(p, args.max_queries, seed=args.seed)
        texts = p.texts(args.text_mode)
        for method, scorer in [("bm25", BM25(texts)), ("sbert", dense_scorer(encode(model, texts)))]:
            m = metrics(evaluate_ranks(scorer, p, qs, pool=args.pool))
            rows.append(dict(project=name, tracker=p.tracker, method=method, **m))
        print(f"{name:12s} done in {time.time() - t0:.0f}s")

    out = pd.DataFrame(rows).round(4)
    out.to_csv(args.out, index=False)
    print("\n" + out.to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
