"""Recompute Recall@10 gain CIs with a cluster bootstrap from saved per-query ranks.

Mentor feedback: dev queries cluster (8 of Firefox's 44 gains at E=16 report one regression),
so the effective sample is smaller than the query count. This script needs no GPU: it reads a
*_ranks.csv written by run_curve.py, groups queries by duplicate cluster (union-find over usable
pairs), and reports for every (project, epochs, seed) the per-query CI next to the cluster CI.

Examples:
    !python scripts/cluster_ci.py results/curve_v2_ranks.csv
    !python scripts/cluster_ci.py results/curve_hardneg_ranks.csv results/curve_reverse_ranks.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from bugtriage.data import cluster_ids, load_project
from bugtriage.eval import cluster_paired_boot, paired_boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ranks_csv", nargs="+")
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()

    clusters = {}   # project name -> {issue_id: cluster id}, loaded once per project
    for path in args.ranks_csv:
        df = pd.read_csv(path)
        rows = []
        for proj in sorted(df["project"].unique()):
            if proj not in clusters:
                clusters[proj] = cluster_ids(load_project(proj, args.root))
            d = df[df["project"] == proj]
            base = d[d["epochs"] == 0].set_index("query")["rank"]
            for (seed, ep), ft in d[d["epochs"] > 0].groupby(["seed", "epochs"]):
                ft = ft.set_index("query")["rank"]
                g, lo, hi = paired_boot(base, ft, k=args.k, B=args.B, seed=int(seed))
                c = cluster_paired_boot(base, ft, clusters[proj], k=args.k, B=args.B, seed=int(seed))
                rows.append(dict(project=proj, epochs=int(ep), seed=int(seed), n=c["n"],
                                 n_clusters=c["n_clusters"], max_cluster=c["max_cluster"], gain=g,
                                 query_lo=lo, query_hi=hi, cluster_lo=c["lo"], cluster_hi=c["hi"],
                                 # >1 means the cluster CI is wider than the per-query CI
                                 width_ratio=(c["hi"] - c["lo"]) / max(hi - lo, 1e-9)))
        out = pd.DataFrame(rows).round(4)
        out_path = Path(path).with_name(Path(path).stem.replace("_ranks", "") + "_cluster_ci.csv")
        out.to_csv(out_path, index=False)

        # Seed-averaged summary: does the gain's CI still exclude zero under the cluster bootstrap?
        s = out.groupby(["project", "epochs"]).agg(
            n=("n", "first"), clusters=("n_clusters", "first"), gain=("gain", "mean"),
            q_lo=("query_lo", "mean"), q_hi=("query_hi", "mean"),
            c_lo=("cluster_lo", "mean"), c_hi=("cluster_hi", "mean"),
            width_ratio=("width_ratio", "mean")).round(3)
        s["excl_0_query"] = s["q_lo"] > 0
        s["excl_0_cluster"] = s["c_lo"] > 0
        print(f"\n=== {path} (mean over seeds) ===\n" + s.to_string())
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
