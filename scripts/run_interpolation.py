"""Weight interpolation between the zero-shot and the fine-tuned encoder (WiSE-FT style).

Longer fine-tuning helps the source project but costs transfer. Here each seed is fine-tuned once
for E epochs, and models in between are built by mixing weights:
    theta(alpha) = (1 - alpha) * theta_zero_shot + alpha * theta_fine_tuned
alpha = 0 is the zero-shot model, alpha = 1 the fine-tuned one (Wortsman et al., 2022, "Robust
fine-tuning of zero-shot models"). The question: does a middle alpha keep most of the source gain
while recovering the transfer that long training loses?

Outputs have the same columns as run_curve.py, with the `epochs` column holding alpha x 100
(25, 50, 75, 100) and the zero-shot model as epochs 0, so cluster_ci.py, compare_runs.py and
checkpoint_select.py work on them unchanged.

Example (GCP or Colab T4, about 25 minutes for MiniLM):
    python scripts/run_interpolation.py --epochs 16 --alphas 0.25 0.5 0.75 1 --seeds 42 43 44 \
        --out results/interp_minilm_e16.csv --resume --gcs gs://bug-triage-4705-results/results
"""

import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from bugtriage.data import leakage_table, load_all, sample_queries, temporal_split, train_pairs
from bugtriage.eval import boot_ci, dense_scorer, encode, evaluate_ranks, flips, paired_boot
from bugtriage.train import DEFAULT_MODEL, finetune, load_model

MODELS = {"minilm": DEFAULT_MODEL, "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def upload(paths, gcs):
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


def mix(base: dict, tuned: dict, alpha: float) -> dict:
    """Interpolate floating-point tensors; integer buffers (e.g. position ids) come from the tuned model."""
    return {k: ((1 - alpha) * base[k] + alpha * v) if v.is_floating_point() else v for k, v in tuned.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--model", default="minilm", help="minilm, mpnet, or a Hugging Face model name")
    ap.add_argument("--train-project", default="firefox")
    ap.add_argument("--targets", nargs="+", default=["thunderbird", "spark", "vscode"])
    ap.add_argument("--epochs", type=int, default=16, help="fine-tuning budget of the model at alpha = 1")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gcs", default=None)
    ap.add_argument("--out", default="results/interp_minilm_e16.csv")
    args = ap.parse_args()

    model_name = MODELS.get(args.model, args.model)
    src = args.train_project
    names = [src] + [t for t in args.targets if t != src]
    projects = load_all(args.root, names)
    train_q, dev_q, test_q = temporal_split(projects[src])
    pairs = train_pairs(projects[src], train_q)
    queries = {n: sample_queries(projects[n], args.max_queries, subset=dev_q if n == src else None) for n in names}
    assert not (set(queries[src]) & set(test_q)), "locked test queries leaked into evaluation"
    leak = leakage_table(projects[src], train_q, queries[src])
    leaked = set(leak.loc[leak["gold_in_train"], "query"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranks_path = out_path.with_name(out_path.stem + "_ranks.csv")
    outputs = [out_path, ranks_path]
    done = set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev["seed"], prev["epochs"]))
        print(f"resuming: {len(done)} finished (seed, alpha) runs")
    elif not args.resume:
        for p in outputs:
            p.unlink(missing_ok=True)

    texts = {n: projects[n].texts() for n in names}
    base = load_model(model_name)
    base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    base_ranks = {n: evaluate_ranks(dense_scorer(encode(base, texts[n])), projects[n], queries[n]) for n in names}
    if not ranks_path.exists():
        append_csv(pd.DataFrame([dict(seed=-1, epochs=0, project=n, query=int(q), rank=int(r))
                                 for n in names for q, r in base_ranks[n].items()]), ranks_path)

    for seed in args.seeds:
        todo = [a for a in args.alphas if (seed, round(a * 100)) not in done]
        if not todo:
            print(f"seed {seed}: already done, skipped")
            continue
        t0 = time.time()
        tuned, _ = finetune(pairs, model_name, epochs=args.epochs, seed=seed)
        tuned_state = {k: v.detach().clone() for k, v in tuned.state_dict().items()}
        del tuned
        for a in todo:
            base.load_state_dict(mix(base_state, tuned_state, a))
            base.eval()
            rows, rank_rows = [], []
            for n in names:
                r = evaluate_ranks(dense_scorer(encode(base, texts[n])), projects[n], queries[n])
                gain, lo, hi = paired_boot(base_ranks[n], r, seed=seed)
                clean = r.index.difference(list(leaked)) if n == src else r.index
                gain_c, lo_c, hi_c = paired_boot(base_ranks[n].loc[clean], r.loc[clean], seed=seed)
                rows.append(dict(seed=seed, epochs=round(a * 100), alpha=a, train_epochs=args.epochs, project=n,
                                 role="source-dev" if n == src else "unseen",
                                 R10_zero_shot=boot_ci(base_ranks[n])[0], R10=boot_ci(r)[0],
                                 gain=gain, gain_lo=lo, gain_hi=hi, n=len(r),
                                 gain_clean=gain_c, gain_clean_lo=lo_c, gain_clean_hi=hi_c, n_clean=len(clean),
                                 **{f"flip_{k}": v for k, v in flips(base_ranks[n], r).items() if k != "n"}))
                rank_rows += [dict(seed=seed, epochs=round(a * 100), project=n, query=int(q), rank=int(v))
                              for q, v in r.items()]
            append_csv(pd.DataFrame(rows).round(4), out_path)
            append_csv(pd.DataFrame(rank_rows), ranks_path)
            upload(outputs, args.gcs)
            print(f"seed {seed} alpha {a}: saved")
        base.load_state_dict(base_state)   # back to zero-shot for the next seed
        del tuned_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"seed {seed}: {time.time() - t0:.0f}s")

    out = pd.read_csv(out_path)
    print("\nRecall@10 gain over zero-shot by alpha (mean over seeds):\n"
          + out.groupby(["alpha", "project"])["gain"].mean().round(3).unstack("project").to_string())
    print(f"\nsaved {out_path}, {ranks_path.name}")


if __name__ == "__main__":
    main()
