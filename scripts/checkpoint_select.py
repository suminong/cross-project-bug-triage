"""Checkpoint selection: which epoch budget would we pick, and what does that cost each target?

In practice the target project is unseen, so the epoch budget must be chosen on the source dev set.
For each run and seed this script compares three choices of epochs:
  source-selected: the epoch with the best source-dev Recall@10 (mean over sources if several)
  oracle:          the best epoch for that target (not available in practice; an upper bound)
  E=1:             the shortest budget, a cheap default
and reports each target's gain under each choice and the regret (oracle minus source-selected).
No GPU needed: this reads the curve CSVs written by run_curve.py.

Example:
    python scripts/checkpoint_select.py results/curve_v2.csv results/curve_reverse_3seeds.csv \
        results/curve_hardneg_3seeds.csv results/curve_multisource.csv --out results/checkpoint_selection.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("curves", nargs="+", help="curve CSVs from run_curve.py (not the _ranks files)")
    ap.add_argument("--out", default="results/checkpoint_selection.csv")
    args = ap.parse_args()

    rows = []
    for path in args.curves:
        df = pd.read_csv(path)
        run = Path(path).stem
        for seed, d in df.groupby("seed"):
            src = d[d["role"] == "source-dev"]
            # Best epoch on the source dev set; ties go to the shorter (cheaper) budget
            src_score = src.groupby("epochs")["R10"].mean()
            e_src = int(src_score[src_score == src_score.max()].index.min())
            e_min = int(d["epochs"].min())
            for proj, t in d[d["role"] == "unseen"].groupby("project"):
                g = t.set_index("epochs")["gain"]
                e_orc = int(g[g == g.max()].index.min())
                rows.append(dict(run=run, seed=int(seed), target=proj, src_epoch=e_src,
                                 gain_src_selected=g.loc[e_src], oracle_epoch=e_orc, gain_oracle=g.loc[e_orc],
                                 gain_shortest=g.loc[e_min], regret=g.loc[e_orc] - g.loc[e_src]))

    out = pd.DataFrame(rows).round(4)
    out.to_csv(args.out, index=False)
    summary = out.groupby(["run", "target"]).agg(
        src_epoch=("src_epoch", lambda s: "/".join(map(str, s))),
        oracle_epoch=("oracle_epoch", lambda s: "/".join(map(str, s))),
        gain_src_selected=("gain_src_selected", "mean"), gain_oracle=("gain_oracle", "mean"),
        gain_shortest=("gain_shortest", "mean"), regret=("regret", "mean")).round(3)
    print("Target Recall@10 gain under each epoch choice (mean over seeds; epochs listed per seed)\n"
          + summary.to_string())
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
