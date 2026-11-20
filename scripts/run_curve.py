"""Training curve: fine-tune on one project for several epoch budgets and seeds, and measure the
Recall@10 gain over zero-shot SBERT on the source project's dev split and on unseen projects.

The source project's newest 10% of queries form a locked test set and are never evaluated here.

Source-dev queries whose gold report also appears in a training pair (duplicates form clusters,
A-B in train and B-C in dev) are flagged; every gain is also reported on the clean subset without
them. Per-query ranks are saved next to the output for the qualitative look (inspect_flips.py).

Examples (Colab, about 30-40 min each on a T4):
    !python scripts/run_curve.py --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve.csv
    # BM25 hard negatives
    !python scripts/run_curve.py --hard-negatives --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_hardneg.csv
    # Reverse direction: train on Thunderbird, Firefox becomes an unseen target
    !python scripts/run_curve.py --train-project thunderbird --targets firefox spark vscode \
        --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_reverse.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from bugtriage.data import leakage_table, load_all, sample_queries, temporal_split, train_pairs, train_triples_bm25
from bugtriage.eval import boot_ci, dense_scorer, encode, evaluate_ranks, flips, paired_boot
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
    ap.add_argument("--hard-negatives", action="store_true",
                    help="add one BM25-mined hard negative per training pair (same project, filed earlier, not a duplicate)")
    ap.add_argument("--out", default="results/curve.csv")
    args = ap.parse_args()

    src = args.train_project
    names = [src] + [t for t in args.targets if t != src]
    projects = load_all(args.root, names)

    train_q, dev_q, test_q = temporal_split(projects[src])
    locked = set(test_q)
    if args.hard_negatives:
        pairs = train_triples_bm25(projects[src], train_q, args.text_mode)
        kind = "train triples (with BM25 hard negatives)"
    else:
        pairs = train_pairs(projects[src], train_q, args.text_mode)
        kind = "train pairs"
    print(f"{src}: {len(train_q)} train / {len(dev_q)} dev / {len(test_q)} locked test queries, {len(pairs)} {kind}")

    queries = {n: (sample_queries(projects[n], args.max_queries, subset=dev_q) if n == src
                   else sample_queries(projects[n], args.max_queries)) for n in names}
    assert not (set(queries[src]) & locked), "locked test queries leaked into evaluation"

    leak = leakage_table(projects[src], train_q, queries[src])
    leaked = set(leak.loc[leak["gold_in_train"], "query"])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    leak.to_csv(out_path.with_name(out_path.stem + "_leakage.csv"), index=False)
    print(f"{src} dev: {len(leaked)}/{len(leak)} queries have a gold report inside a training pair "
          f"({leak['cluster_in_train'].sum()} share a duplicate cluster with training)")

    base = load_model(args.model)
    base_ranks = {n: evaluate_ranks(dense_scorer(encode(base, projects[n].texts(args.text_mode))), projects[n], queries[n])
                  for n in names}
    del base

    rank_rows = [dict(seed=-1, epochs=0, project=n, query=int(q), rank=int(r))
                 for n in names for q, r in base_ranks[n].items()]
    rows = []
    for seed in args.seeds:
        for ep in args.epochs:
            t0 = time.time()
            model, losses = finetune(pairs, args.model, epochs=ep, batch_size=args.batch_size, lr=args.lr, seed=seed)
            for n in names:
                r = evaluate_ranks(dense_scorer(encode(model, projects[n].texts(args.text_mode))), projects[n], queries[n])
                gain, lo, hi = paired_boot(base_ranks[n], r, seed=seed)
                clean = r.index.difference(list(leaked)) if n == src else r.index
                gain_c, lo_c, hi_c = paired_boot(base_ranks[n].loc[clean], r.loc[clean], seed=seed)
                rows.append(dict(seed=seed, epochs=ep, project=n, role="source-dev" if n == src else "unseen",
                                 R10_zero_shot=boot_ci(base_ranks[n])[0], R10=boot_ci(r)[0],
                                 gain=gain, gain_lo=lo, gain_hi=hi, n=len(r),
                                 gain_clean=gain_c, gain_clean_lo=lo_c, gain_clean_hi=hi_c, n_clean=len(clean),
                                 **{f"flip_{k}": v for k, v in flips(base_ranks[n], r).items() if k != "n"},
                                 final_loss=sum(losses[-10:]) / min(10, len(losses))))
                rank_rows += [dict(seed=seed, epochs=ep, project=n, query=int(q), rank=int(v)) for q, v in r.items()]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"seed {seed} epochs {ep}: {time.time() - t0:.0f}s, final loss {rows[-1]['final_loss']:.3f}")

    out = pd.DataFrame(rows).round(4)
    out.to_csv(out_path, index=False)
    pd.DataFrame(rank_rows).to_csv(out_path.with_name(out_path.stem + "_ranks.csv"), index=False)
    summary = out.groupby(["epochs", "project"])["gain"].agg(["mean", "std"]).round(3).unstack("project")
    print("\nRecall@10 gain over zero-shot (mean and std over seeds):\n" + summary.to_string())
    clean = out[out["role"] == "source-dev"].groupby("epochs")[["gain", "gain_clean"]].mean().round(3)
    print(f"\n{src} dev gain, all queries vs. clean subset (gold never seen in training):\n" + clean.to_string())
    fl = out.groupby(["epochs", "project"])[["flip_gained", "flip_lost", "flip_net", "n"]].mean().round(1)
    print("\nQueries flipped at Recall@10 vs. zero-shot (mean over seeds):\n" + fl.to_string())
    print(f"\nsaved {out_path}, {out_path.stem}_ranks.csv, {out_path.stem}_leakage.csv")


if __name__ == "__main__":
    main()
