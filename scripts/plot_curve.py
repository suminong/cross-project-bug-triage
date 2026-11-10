"""Plot the training curve saved by run_curve.py.

Example:
    !python scripts/plot_curve.py results/curve.csv --out results/curve.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"firefox": "#2f6fdb", "thunderbird": "#8a5cf6", "spark": "#e08a1e",
          "vscode": "#d9485f", "cassandra": "#3b9b6b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results/curve.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    agg = (df.groupby(["project", "role", "epochs"])
             .agg(gain=("gain", "mean"), lo=("gain_lo", "mean"), hi=("gain_hi", "mean"))
             .reset_index())
    epochs = sorted(df["epochs"].unique())

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (name, role), t in agg.groupby(["project", "role"]):
        t = t.sort_values("epochs")
        c = COLORS.get(name)
        ax.plot(np.r_[0, t["epochs"]], np.r_[0, t["gain"]], marker="o", color=c,
                linewidth=2.2 if role == "source-dev" else 1.4,
                label=f"{name} ({'trained on, dev' if role == 'source-dev' else 'unseen'})")
        ax.fill_between(t["epochs"], t["lo"], t["hi"], color=c, alpha=0.12)
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0] + epochs, [str(e) for e in [0] + epochs])
    ax.set_xlabel("training epochs on source project")
    ax.set_ylabel("Recall@10 gain over zero-shot")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    n_seeds = df["seed"].nunique()
    ax.set_title(f"Does longer training specialize the model? ({n_seeds} seed{'s' if n_seeds > 1 else ''})", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
