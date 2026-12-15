"""Training curve: fine-tune on one or more source projects for several epoch budgets and seeds,
and measure the Recall@10 gain over zero-shot SBERT on each source's dev split and on unseen projects.

Each source project's newest 10% of queries form a locked test set and are never evaluated here.

Source-dev queries whose gold report also appears in a training pair (duplicates form clusters,
A-B in train and B-C in dev) are flagged; every gain is also reported on the clean subset without
them. Per-query ranks are saved next to the output for the qualitative look (inspect_flips.py).

Results are appended after every (seed, epochs) run, so a crash or a preempted Spot VM loses at
most one run: rerun the same command with --resume to skip finished runs. With --gcs, the three
output files are also copied to a Cloud Storage folder after every run.

Examples (Colab or a GCP T4, about 30-40 min per source project for 3 seeds):
    python scripts/run_curve.py --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve.csv
    # BM25 hard negatives
    python scripts/run_curve.py --hard-negatives --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_hardneg.csv
    # Reverse direction: train on Thunderbird, Firefox becomes an unseen target
    python scripts/run_curve.py --train-project thunderbird --targets firefox spark vscode \
        --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_reverse.csv
    # Tracker-diverse multi-source: Firefox (Bugzilla) + Spark (Jira), Spark upsampled to Firefox's size
    python scripts/run_curve.py --train-project firefox spark --balance --targets vscode thunderbird cassandra \
        --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_ff_spark_bal.csv --resume
    # Template ablation: Firefox training text without its report-template lines
    python scripts/run_curve.py --strip-templates --epochs 1 2 4 8 16 --seeds 42 43 44 \
        --out results/curve_notemplate.csv --resume
    # Multi-source: train on Firefox + Thunderbird together, resumable, backed up to a bucket
    python scripts/run_curve.py --train-project firefox thunderbird --targets spark vscode \
        --epochs 1 2 4 8 16 --seeds 42 43 44 --out results/curve_multisource.csv \
        --resume --gcs gs://bug-triage-4705-results/results
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bugtriage.data import (leakage_table, load_all, sample_queries, template_lines, temporal_split, texts_without_templates,
                            train_pairs, train_triples_bm25)
from bugtriage.eval import boot_ci, dense_scorer, encode, evaluate_ranks, flips, paired_boot
from bugtriage.train import DEFAULT_MODEL, finetune, load_model


def append_csv(df: pd.DataFrame, path: Path) -> None:
    """Append rows, writing the header only when the file is new."""
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def upload(paths: list[Path], gcs: str | None) -> None:
    """Copy finished outputs to Cloud Storage; a failed copy only warns, it never stops training."""
    if not gcs:
        return
    for p in paths:
        if p.exists():
            try:
                r = subprocess.run(["gcloud", "storage", "cp", "-q", str(p), f"{gcs.rstrip('/')}/{p.name}"],
                                   capture_output=True, text=True)
            except FileNotFoundError:
                print("warning: gcloud not found, skipping upload")
                return
            if r.returncode != 0:
                print(f"warning: upload of {p.name} failed: {r.stderr.strip()[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train-project", nargs="+", default=["firefox"],
                    help="one or more source projects; their training pairs are pooled")
    ap.add_argument("--targets", nargs="+", default=["thunderbird", "spark", "vscode"])
    ap.add_argument("--epochs", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--text-mode", default="summary+desc", choices=["summary", "summary+desc"])
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--hard-negatives", action="store_true",
                    help="add one BM25-mined hard negative per training pair (same project, filed earlier, not a duplicate)")
    ap.add_argument("--strip-templates", action="store_true",
                    help="remove each source's template lines (repeated in >= 1%% of its reports) from its training "
                         "text only; evaluation text is unchanged")
    ap.add_argument("--balance", action="store_true",
                    help="with several sources, upsample each source's pairs (with replacement) to the largest source's count")
    ap.add_argument("--resume", action="store_true",
                    help="keep existing outputs and skip (seed, epochs) runs already in them")
    ap.add_argument("--gcs", default=None, help="Cloud Storage folder to copy outputs to, e.g. gs://bucket/results")
    ap.add_argument("--out", default="results/curve.csv")
    args = ap.parse_args()

    srcs = list(dict.fromkeys(args.train_project))
    names = srcs + [t for t in args.targets if t not in srcs]
    projects = load_all(args.root, names)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranks_path = out_path.with_name(out_path.stem + "_ranks.csv")
    leak_path = out_path.with_name(out_path.stem + "_leakage.csv")
    outputs = [out_path, ranks_path, leak_path]

    done = set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev["seed"], prev["epochs"]))
        print(f"resuming: {len(done)} finished (seed, epochs) runs in {out_path}")
    elif not args.resume:
        for p in outputs:
            p.unlink(missing_ok=True)

    # Pool training data over sources; each source keeps its own dev and locked test split
    pairs, queries, leaked, leak_tables = [], {}, {}, []
    per_source = {}
    for s in srcs:
        train_q, dev_q, test_q = temporal_split(projects[s])
        if args.hard_negatives and args.strip_templates:
            raise SystemExit("--strip-templates is not combined with --hard-negatives")
        if args.hard_negatives:
            p = train_triples_bm25(projects[s], train_q, args.text_mode)
        elif args.strip_templates:
            tmpl = template_lines(projects[s].bugs)
            stripped = texts_without_templates(projects[s].bugs, tmpl)
            before = projects[s].texts(args.text_mode)
            changed = sum(a != b for a, b in zip(before, stripped))
            print(f"{s}: {len(tmpl)} template lines removed from training text; {changed}/{len(before)} reports changed")
            p = train_pairs(projects[s], train_q, args.text_mode, texts=stripped)
        else:
            p = train_pairs(projects[s], train_q, args.text_mode)
        per_source[s] = p
        queries[s] = sample_queries(projects[s], args.max_queries, subset=dev_q)
        assert not (set(queries[s]) & set(test_q)), f"{s}: locked test queries leaked into evaluation"
        leak = leakage_table(projects[s], train_q, queries[s]).assign(project=s)
        leaked[s] = set(leak.loc[leak["gold_in_train"], "query"])
        leak_tables.append(leak)
        print(f"{s}: {len(train_q)} train / {len(dev_q)} dev / {len(test_q)} locked test queries, "
              f"{len(p)} {'triples (BM25 hard negatives)' if args.hard_negatives else 'pairs'}; "
              f"{len(leaked[s])}/{len(leak)} dev queries have a gold report inside a training pair "
              f"({leak['cluster_in_train'].sum()} share a duplicate cluster with training)")
    # Optionally balance sources so a small project is not drowned out by a large one
    target_n = max(len(p) for p in per_source.values())
    rng = np.random.default_rng(0)
    for s, p in per_source.items():
        if args.balance and len(p) < target_n:
            extra = rng.choice(len(p), size=target_n - len(p), replace=True)
            p = p + [p[i] for i in extra]
            print(f"{s}: upsampled to {len(p)} training items (--balance)")
        pairs += p
    print(f"pooled training items: {len(pairs)}")
    for n in names:
        if n not in srcs:
            queries[n] = sample_queries(projects[n], args.max_queries)
    pd.concat(leak_tables).to_csv(leak_path, index=False)

    # Zero-shot ranks are deterministic, so they are recomputed on resume but written only once
    base = load_model(args.model)
    base_ranks = {n: evaluate_ranks(dense_scorer(encode(base, projects[n].texts(args.text_mode))), projects[n], queries[n])
                  for n in names}
    del base
    if not ranks_path.exists():
        append_csv(pd.DataFrame([dict(seed=-1, epochs=0, project=n, query=int(q), rank=int(r))
                                 for n in names for q, r in base_ranks[n].items()]), ranks_path)
    upload(outputs, args.gcs)

    for seed in args.seeds:
        for ep in args.epochs:
            if (seed, ep) in done:
                print(f"seed {seed} epochs {ep}: already done, skipped")
                continue
            t0 = time.time()
            model, losses = finetune(pairs, args.model, epochs=ep, batch_size=args.batch_size, lr=args.lr, seed=seed)
            rows, rank_rows = [], []
            for n in names:
                r = evaluate_ranks(dense_scorer(encode(model, projects[n].texts(args.text_mode))), projects[n], queries[n])
                gain, lo, hi = paired_boot(base_ranks[n], r, seed=seed)
                clean = r.index.difference(list(leaked[n])) if n in srcs else r.index
                gain_c, lo_c, hi_c = paired_boot(base_ranks[n].loc[clean], r.loc[clean], seed=seed)
                rows.append(dict(seed=seed, epochs=ep, project=n, role="source-dev" if n in srcs else "unseen",
                                 R10_zero_shot=boot_ci(base_ranks[n])[0], R10=boot_ci(r)[0],
                                 gain=gain, gain_lo=lo, gain_hi=hi, n=len(r),
                                 gain_clean=gain_c, gain_clean_lo=lo_c, gain_clean_hi=hi_c, n_clean=len(clean),
                                 **{f"flip_{k}": v for k, v in flips(base_ranks[n], r).items() if k != "n"},
                                 final_loss=sum(losses[-10:]) / min(10, len(losses))))
                rank_rows += [dict(seed=seed, epochs=ep, project=n, query=int(q), rank=int(v)) for q, v in r.items()]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Save this run before starting the next one
            append_csv(pd.DataFrame(rows).round(4), out_path)
            append_csv(pd.DataFrame(rank_rows), ranks_path)
            upload(outputs, args.gcs)
            print(f"seed {seed} epochs {ep}: {time.time() - t0:.0f}s, final loss {rows[-1]['final_loss']:.3f}, saved")

    out = pd.read_csv(out_path)
    summary = out.groupby(["epochs", "project"])["gain"].agg(["mean", "std"]).round(3).unstack("project")
    print("\nRecall@10 gain over zero-shot (mean and std over seeds):\n" + summary.to_string())
    clean = out[out["role"] == "source-dev"].groupby(["project", "epochs"])[["gain", "gain_clean"]].mean().round(3)
    print("\nSource dev gain, all queries vs. clean subset (gold never seen in training):\n" + clean.to_string())
    fl = out.groupby(["epochs", "project"])[["flip_gained", "flip_lost", "flip_net", "n"]].mean().round(1)
    print("\nQueries flipped at Recall@10 vs. zero-shot (mean over seeds):\n" + fl.to_string())
    print(f"\nsaved {out_path}, {ranks_path.name}, {leak_path.name}" + (f" (copied to {args.gcs})" if args.gcs else ""))


if __name__ == "__main__":
    main()
