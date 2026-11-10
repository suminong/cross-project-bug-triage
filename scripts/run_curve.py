"""Training curve: fine-tune on one project for several epoch budgets and seeds, and measure the
Recall@10 gain over zero-shot SBERT on the source project's dev split and on unseen projects.

The source project's newest 10% of queries form a locked test set and are never evaluated here.

Example (Colab, about 30-40 min on a T4):
    !python scripts/run_curve.py --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from bugtriage.data import load_all, sample_queries, temporal_split, train_pairs
from bugtriage.eval import boot_ci, dense_scorer, encode, evaluate_ranks, paired_boot
from bugtriage.train import DEFAULT_MODEL, finetune, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train-project", default="firefox")
    ap.add_argument("--targets", nargs="+", default=["thunderbird", "spark", "vscode"])
    ap.add_argument("--epochs", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--text-mode", default="summary+desc", choices=["summary", "summary+desc"])
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--out", default="results/curve.csv")
    args = ap.parse_args()

    src = args.train_project
    names = [src] + [t for t in args.targets if t != src]
    projects = load_all(args.root, names)

    train_q, dev_q, test_q = temporal_split(projects[src])
    locked = set(test_q)
    pairs = train_pairs(projects[src], train_q, args.text_mode)
    print(f"{src}: {len(train_q)} train / {len(dev_q)} dev / {len(test_q)} locked test queries, {len(pairs)} train pairs")

    queries = {n: (sample_queries(projects[n], args.max_queries, subset=dev_q) if n == src
                   else sample_queries(projects[n], args.max_queries)) for n in names}
    assert not (set(queries[src]) & locked), "locked test queries leaked into evaluation"

    base = load_model(args.model)
    base_ranks = {n: evaluate_ranks(dense_scorer(encode(base, projects[n].texts(args.text_mode))), projects[n], queries[n])
                  for n in names}
    del base

    rows = []
    for seed in args.seeds:
        for ep in args.epochs:
            t0 = time.time()
            model, losses = finetune(pairs, args.model, epochs=ep, batch_size=args.batch_size, lr=args.lr, seed=seed)
            for n in names:
                r = evaluate_ranks(dense_scorer(encode(model, projects[n].texts(args.text_mode))), projects[n], queries[n])
                gain, lo, hi = paired_boot(base_ranks[n], r, seed=seed)
                rows.append(dict(seed=seed, epochs=ep, project=n, role="source-dev" if n == src else "unseen",
                                 R10_zero_shot=boot_ci(base_ranks[n])[0], R10=boot_ci(r)[0],
                                 gain=gain, gain_lo=lo, gain_hi=hi, n=len(r), final_loss=sum(losses[-10:]) / min(10, len(losses))))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"seed {seed} epochs {ep}: {time.time() - t0:.0f}s, final loss {rows[-1]['final_loss']:.3f}")

    out = pd.DataFrame(rows).round(4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = out.groupby(["epochs", "project"])["gain"].agg(["mean", "std"]).round(3).unstack("project")
    print("\nRecall@10 gain over zero-shot (mean and std over seeds):\n" + summary.to_string())
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
