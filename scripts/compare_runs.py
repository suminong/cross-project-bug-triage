"""Paired comparison of two training setups on the same queries (e.g. hard negatives vs. in-batch).

Each run's gain has its own CI, but whether B beats A needs a direct paired test. For every
(project, epochs) present in both ranks files, each query's Recall@10 hit is averaged over the
seeds the two runs share, and the per-query difference (B - A) gets a 95% cluster bootstrap CI
(whole duplicate clusters resampled). No GPU needed: this reads *_ranks.csv from run_curve.py.

Example:
    python scripts/compare_runs.py results/curve_v2_ranks.csv results/curve_hardneg_3seeds_ranks.csv \
        --names in-batch hard-neg --out results/compare_hardneg_vs_inbatch.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from bugtriage.data import cluster_ids, load_project
from bugtriage.eval import cluster_boot_mean


def hits(df: pd.DataFrame, project: str, epochs: int, seeds, k: int) -> pd.DataFrame:
    """query x seed table of top-k hits (1/0) for one project and epoch budget."""
    d = df[(df["project"] == project) & (df["epochs"] == epochs) & (df["seed"].isin(seeds))]
    return (d.pivot(index="query", columns="seed", values="rank") <= k).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ranks_a", help="baseline run (A)")
    ap.add_argument("ranks_b", help="compared run (B)")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    na, nb = args.names

    a, b = pd.read_csv(args.ranks_a), pd.read_csv(args.ranks_b)
    rows = []
    for proj in sorted(set(a["project"]) & set(b["project"])):
        groups = cluster_ids(load_project(proj, args.root))
        for ep in sorted(set(a["epochs"]) & set(b["epochs"]) - {0}):
            seeds = sorted(set(a.loc[a["epochs"] == ep, "seed"]) & set(b.loc[b["epochs"] == ep, "seed"]))
            if not seeds:
                continue
            ha = hits(a, proj, ep, seeds, args.k).mean(axis=1)
            hb = hits(b, proj, ep, seeds, args.k).mean(axis=1)
            common = ha.index.intersection(hb.index)
            if len(common) < len(ha.index.union(hb.index)):
                print(f"note: {proj} E={ep}: {len(common)} shared queries "
                      f"(the runs sampled different queries; only shared ones are compared)")
            diff = hb.loc[common] - ha.loc[common]
            c = cluster_boot_mean(diff, groups, B=args.B)
            rows.append({"project": proj, "epochs": int(ep), "seeds": len(seeds), "n": c["n"],
                         "clusters": c["n_clusters"], f"R10_{na}": ha.loc[common].mean(),
                         f"R10_{nb}": hb.loc[common].mean(), "diff": c["mean"], "lo": c["lo"], "hi": c["hi"],
                         # queries hit more often (over seeds) by B than by A, and the reverse
                         f"{nb}_better": int((diff > 0).sum()), f"{na}_better": int((diff < 0).sum())})

    if not rows:
        raise SystemExit("no (project, epochs, seed) runs are shared by the two files")
    out = pd.DataFrame(rows).round(4)
    out["excl_0"] = (out["lo"] > 0) | (out["hi"] < 0)
    print(f"Recall@{args.k}: {nb} - {na} (seed-averaged per query, 95% cluster bootstrap CI)\n"
          + out.set_index(["project", "epochs"]).to_string())
    path = Path(args.out) if args.out else Path(args.ranks_b).with_name(f"compare_{nb}_vs_{na}.csv")
    out.to_csv(path, index=False)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
