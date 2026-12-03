"""Locked test: evaluate the pre-registered final configurations on the source project's test split.

The newest 10% of the source project's queries (the locked test set) are never evaluated anywhere
else. This script is meant to be run ONCE, after the configurations in results/FINAL_CONFIG.md
are fixed. It refuses to overwrite an existing output; --resume only fills in (config, seed) runs
that a stopped VM did not finish, it never re-runs a finished one.

For each configuration and seed it reports zero-shot and fine-tuned Recall@1/5/10 and MRR on the
locked test queries, the Recall@10 gain with a paired bootstrap CI, and the gain on the clean
subset (test queries whose gold report never appears in a training pair).

Example (GCP T4, Spot VM):
    python scripts/run_test.py --configs minilm@16 minilm@1 mpnet@16 mpnet@1 --seeds 42 43 44 \
        --out results/test_locked.csv --gcs gs://bug-triage-4705-results/results
"""

import argparse
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

from bugtriage.data import leakage_table, load_all, temporal_split, train_pairs
from bugtriage.eval import dense_scorer, encode, evaluate_ranks, metrics, paired_boot
from bugtriage.train import DEFAULT_MODEL, finetune, load_model

MODELS = {"minilm": DEFAULT_MODEL, "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def upload(paths: list[Path], gcs: str | None) -> None:
    """Copy outputs to Cloud Storage; a failed copy only warns."""
    if not gcs:
        return
    for p in paths:
        if not p.exists():
            continue
        try:
            r = subprocess.run(["gcloud", "storage", "cp", "-q", str(p), f"{gcs.rstrip('/')}/{p.name}"],
                               capture_output=True, text=True)
        except FileNotFoundError:
            print("warning: gcloud not found, skipping upload")
            return
        if r.returncode != 0:
            print(f"warning: upload of {p.name} failed: {r.stderr.strip()[:200]}")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "unknown"


def parse_config(s: str) -> tuple[str, str, int]:
    """'mpnet@16' -> ('mpnet@16', model name, 16)."""
    name, ep = s.split("@")
    if name not in MODELS:
        raise SystemExit(f"unknown model '{name}' in config '{s}'; choose from {sorted(MODELS)}")
    return s, MODELS[name], int(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--train-project", default="firefox")
    ap.add_argument("--configs", nargs="+", required=True, help="model@epochs, e.g. minilm@16 mpnet@1")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--text-mode", default="summary+desc", choices=["summary", "summary+desc"])
    ap.add_argument("--resume", action="store_true",
                    help="finish (config, seed) runs missing from an interrupted run; finished ones are never re-run")
    ap.add_argument("--gcs", default=None)
    ap.add_argument("--out", default="results/test_locked.csv")
    args = ap.parse_args()

    configs = [parse_config(c) for c in args.configs]
    out_path = Path(args.out)
    ranks_path = out_path.with_name(out_path.stem + "_ranks.csv")
    log_path = out_path.with_name(out_path.stem + "_log.txt")
    outputs = [out_path, ranks_path, log_path]
    if out_path.exists() and not args.resume:
        raise SystemExit(f"{out_path} exists: the locked test is run once. Use --resume only to finish "
                         f"an interrupted run.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev["config"], prev["seed"]))
        print(f"resuming: {len(done)} finished (config, seed) runs")

    src = args.train_project
    project = load_all(args.root, [src])[src]
    train_q, dev_q, test_q = temporal_split(project)
    pairs = train_pairs(project, train_q, args.text_mode)
    leak = leakage_table(project, train_q, test_q)
    leaked = set(leak.loc[leak["gold_in_train"], "query"])
    with open(log_path, "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} commit={git_commit()} configs={args.configs} "
                f"seeds={args.seeds} test_queries={len(test_q)} leaked={len(leaked)}\n")
    print(f"{src}: {len(train_q)} train / {len(dev_q)} dev / {len(test_q)} locked test queries, {len(pairs)} pairs; "
          f"{len(leaked)} test queries have a gold report inside a training pair")

    texts = project.texts(args.text_mode)
    base_ranks = {}   # zero-shot ranks per base model, computed once
    for cfg, model_name, ep in configs:
        if model_name not in base_ranks:
            base = load_model(model_name)
            base_ranks[model_name] = evaluate_ranks(dense_scorer(encode(base, texts)), project, test_q)
            zs_name = f"{cfg.split('@')[0]}@0"
            have = set(pd.read_csv(ranks_path)["config"]) if ranks_path.exists() else set()
            if zs_name not in have:   # zero-shot ranks are written once, also across resumes
                append_csv(pd.DataFrame([dict(config=zs_name, seed=-1, query=int(q), rank=int(r))
                                         for q, r in base_ranks[model_name].items()]), ranks_path)
            del base
        for seed in args.seeds:
            if (cfg, seed) in done:
                print(f"{cfg} seed {seed}: already done, skipped")
                continue
            t0 = time.time()
            model, _ = finetune(pairs, model_name, epochs=ep, batch_size=args.batch_size, lr=args.lr, seed=seed)
            r = evaluate_ranks(dense_scorer(encode(model, texts)), project, test_q)
            b = base_ranks[model_name]
            gain, lo, hi = paired_boot(b, r, seed=seed)
            clean = r.index.difference(list(leaked))
            gain_c, lo_c, hi_c = paired_boot(b.loc[clean], r.loc[clean], seed=seed)
            m0, m1 = metrics(b), metrics(r)
            row = dict(config=cfg, model=model_name, epochs=ep, seed=seed, n=m1["n"],
                       **{f"zs_{k}": v for k, v in m0.items() if k != "n"}, **{k: v for k, v in m1.items() if k != "n"},
                       gain_R10=gain, gain_lo=lo, gain_hi=hi, gain_clean=gain_c, gain_clean_lo=lo_c,
                       gain_clean_hi=hi_c, n_clean=len(clean))
            append_csv(pd.DataFrame([row]).round(4), out_path)
            append_csv(pd.DataFrame([dict(config=cfg, seed=seed, query=int(q), rank=int(v)) for q, v in r.items()]),
                       ranks_path)
            upload(outputs, args.gcs)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"{cfg} seed {seed}: R@10 {m0['R@10']:.3f} -> {m1['R@10']:.3f} ({time.time() - t0:.0f}s), saved")

    out = pd.read_csv(out_path)
    cols = ["zs_R@10", "R@1", "R@5", "R@10", "MRR", "gain_R10", "gain_clean"]
    summary = out.groupby("config")[cols].agg(["mean", "std"]).round(3)
    print(f"\nLocked test ({src}, newest 10% of queries), mean and std over seeds:\n" + summary.to_string())
    upload(outputs, args.gcs)
    print(f"\nsaved {out_path}, {ranks_path.name}, {log_path.name}")


if __name__ == "__main__":
    main()
