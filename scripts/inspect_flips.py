"""Qualitative look at the queries behind a Recall@10 change.

A change of 0.01-0.02 on ~250 queries is only a handful of queries, so we list them: for one
project, one seed and one epoch budget, which queries moved into the top 10 after fine-tuning
(gained) and which fell out (lost), with the query text and its closest gold report.

Example:
    !python scripts/inspect_flips.py results/curve_ranks.csv --project vscode --epochs 16 --seed 42
    !python scripts/inspect_flips.py results/curve_ranks.csv --project firefox --epochs 16 --seed 42 \
        --leakage results/curve_leakage.csv
    # Error analysis: 50 VS Code queries the fine-tuned model still misses
    !python scripts/inspect_flips.py results/curve_v2_ranks.csv --project vscode --epochs 1 --seed 42 --failures 50
"""

import argparse
from pathlib import Path

import pandas as pd

from bugtriage.data import load_project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ranks_csv")
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--project", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--leakage", default=None, help="curve_leakage.csv, to mark source-dev queries seen in training")
    ap.add_argument("--chars", type=int, default=140, help="characters of each summary to print")
    ap.add_argument("--failures", type=int, default=0,
                    help="instead of flips, sample this many queries the fine-tuned model still misses (rank > k)")
    ap.add_argument("--out", default=None, help="CSV for manual labeling (default: next to ranks_csv)")
    args = ap.parse_args()

    df = pd.read_csv(args.ranks_csv)
    base = df[(df["epochs"] == 0) & (df["project"] == args.project)].set_index("query")["rank"]
    ft = df[(df["epochs"] == args.epochs) & (df["seed"] == args.seed) & (df["project"] == args.project)].set_index("query")["rank"]
    if ft.empty:
        raise SystemExit(f"no rows for project={args.project} epochs={args.epochs} seed={args.seed}")
    common = base.index.intersection(ft.index)
    t = pd.DataFrame({"rank_zero_shot": base.loc[common], "rank_finetuned": ft.loc[common]})
    hit0, hit1 = t["rank_zero_shot"] <= args.k, t["rank_finetuned"] <= args.k
    t["change"] = "same"
    t.loc[~hit0 & hit1, "change"] = "gained"
    t.loc[hit0 & ~hit1, "change"] = "lost"

    leaked = set()
    if args.leakage:
        lk = pd.read_csv(args.leakage)
        leaked = set(lk.loc[lk["gold_in_train"], "query"])
    t["gold_in_train"] = t.index.isin(leaked)

    p = load_project(args.project, args.root)
    b = p.bugs.set_index("issue_id")
    t["query_summary"] = [b.loc[q, "summary"][:args.chars] for q in t.index]
    # Show the earliest gold report as the reference duplicate
    t["gold_id"] = [min(p.gold[q]) for q in t.index]
    t["gold_summary"] = [b.loc[g, "summary"][:args.chars] for g in t["gold_id"]]
    t["label"] = ""   # fill in by hand: e.g. paraphrase, template text, very short, error log, wrong gold

    if args.failures:
        # Error analysis: queries still outside the top k after fine-tuning, a fixed random sample
        miss = t[~hit1]
        sub = miss.sample(n=min(args.failures, len(miss)), random_state=0).sort_values("rank_finetuned")
        print(f"{args.project}, {args.epochs} epochs, seed {args.seed}: {len(miss)} of {len(t)} queries still miss "
              f"the top {args.k}; showing {len(sub)}")
        for q, r in sub.iterrows():
            print(f"- query {q}: rank {r['rank_zero_shot']} -> {r['rank_finetuned']}")
            print(f"    NEW : {r['query_summary']}")
            print(f"    GOLD: {r['gold_summary']}")
        out = Path(args.out) if args.out else Path(args.ranks_csv).with_name(
            f"failures_{args.project}_e{args.epochs}_s{args.seed}.csv")
        sub.reset_index(names="query").to_csv(out, index=False)
        print(f"\nsaved {out} (fill the 'label' column by hand for the error analysis)")
        return

    flips = t[t["change"] != "same"].sort_values(["change", "rank_finetuned"])
    n = len(t)
    print(f"{args.project}, {args.epochs} epochs, seed {args.seed}: n={n}, "
          f"gained {int((t['change'] == 'gained').sum())}, lost {int((t['change'] == 'lost').sum())}, "
          f"net {(hit1.sum() - hit0.sum()):+d} queries = {(hit1.mean() - hit0.mean()):+.3f} Recall@{args.k}")
    if leaked:
        print(f"  of the flipped queries, {int(flips['gold_in_train'].sum())} have a gold report seen in training")
    for change in ["gained", "lost"]:
        sub = flips[flips["change"] == change]
        print(f"\n=== {change.upper()} ({len(sub)}) ===")
        for q, r in sub.iterrows():
            tag = "  [gold seen in training]" if r["gold_in_train"] else ""
            print(f"- query {q}: rank {r['rank_zero_shot']} -> {r['rank_finetuned']}{tag}")
            print(f"    NEW : {r['query_summary']}")
            print(f"    GOLD: {r['gold_summary']}")

    out = Path(args.out) if args.out else Path(args.ranks_csv).with_name(
        f"flips_{args.project}_e{args.epochs}_s{args.seed}.csv")
    flips.reset_index(names="query").to_csv(out, index=False)
    print(f"\nsaved {out} (fill the 'label' column by hand for the error analysis)")


if __name__ == "__main__":
    main()
