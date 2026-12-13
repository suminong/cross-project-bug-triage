"""Figure 2 of the final report: the training-curve pattern under two changes.

(a) training on Thunderbird instead of Firefox, (b) training on Firefox with MPNet (110M).
The bold line is the project trained on. Each line is the mean Recall@10 gain over zero-shot across seeds; the band is the mean of the
per-seed 95% bootstrap bounds, as in Figure 1. Colours match Figure 1 (scripts/plot_curve.py).

Example (from the repo root):
    python scripts/plot_robustness.py results/curve_reverse_3seeds.csv results/curve_mpnet.csv \
        --out fig_robust.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"firefox": "#2f6fdb", "thunderbird": "#8a5cf6", "spark": "#e08a1e",
          "vscode": "#d9485f", "cassandra": "#3b9b6b"}
NAMES = {"firefox": "Firefox", "thunderbird": "Thunderbird", "spark": "Spark",
         "vscode": "VS Code", "cassandra": "Cassandra"}


def curves(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return (df.groupby(["project", "role", "epochs"])
              .agg(gain=("gain", "mean"), lo=("gain_lo", "mean"), hi=("gain_hi", "mean"))
              .reset_index())


def spread(ys: list[float], min_gap: float) -> list[float]:
    """Nudge label heights apart so that no two are closer than min_gap (data units)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out.tolist()


def panel(ax, agg: pd.DataFrame, title: str, letter: str, ymax: float):
    xs_all = sorted(agg["epochs"].unique())
    ends = []
    for (name, role), t in agg.groupby(["project", "role"]):
        t = t.sort_values("epochs")
        c = COLORS.get(name, "#555555")
        src = role == "source-dev"
        # Every curve starts at the zero-shot model (gain 0 at E = 0), as in Figure 1
        ax.plot(np.r_[0, t["epochs"]], np.r_[0, t["gain"]], color=c, marker="o", markersize=3.2,
                linewidth=2.2 if src else 1.3, zorder=3 if src else 2)
        ax.fill_between(t["epochs"], t["lo"], t["hi"], color=c, alpha=0.12, linewidth=0)
        label = NAMES.get(name, name)
        ends.append((float(t["gain"].iloc[-1]), label, c, src))
    # Direct labels at the right end of each line, nudged apart when they would touch
    ys = spread([e[0] for e in ends], min_gap=0.017)
    for (y0, label, c, src), y in zip(ends, ys):
        ax.text(xs_all[-1] * 1.18, y, label, color=c, va="center", fontsize=7.5,
                fontweight="bold" if src else "normal")
    ax.axhline(0, color="#999999", linewidth=0.7, zorder=1)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0] + xs_all, [str(e) for e in [0] + xs_all])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-0.15, xs_all[-1] * 1.1)
    ax.set_ylim(-0.02, ymax)
    ax.set_xlabel("Training epochs (E)")
    ax.set_title(title, loc="left", fontsize=9)
    ax.text(-0.02, 1.13, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reverse_csv")
    ap.add_argument("mpnet_csv")
    ap.add_argument("--out", default="fig_robust.png")
    args = ap.parse_args()

    # Arial or Helvetica where installed (as on macOS), else matplotlib's default sans-serif
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    a, b = curves(args.reverse_csv), curves(args.mpnet_csv)
    ymax = max(a["hi"].max(), b["hi"].max()) + 0.02
    # 5.5 in is the NeurIPS text width; right margin leaves room for the line labels
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.3), sharey=True)
    panel(axes[0], a, "Reverse: same pattern", "a", ymax)
    panel(axes[1], b, "MPNet: Thunderbird peaks at E = 4", "b", ymax)
    axes[0].set_ylabel("Recall@10 gain over zero-shot")
    fig.subplots_adjust(wspace=0.58)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
