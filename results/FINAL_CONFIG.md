# Final configurations for the locked test (pre-registered)

Written on 2026-12-03, before any locked test query was evaluated. The locked test is the newest
10% of Firefox queries (239 queries, filed after every training and dev query). It is run once,
with exactly the configurations below, and no configuration is added or changed after seeing it.

## Configurations

| Config | Encoder | Epochs | Why this one |
| --- | --- | --- | --- |
| `minilm@16` | all-MiniLM-L6-v2 (22M) | 16 | Best epoch on Firefox dev (source-dev selection) |
| `minilm@1` | all-MiniLM-L6-v2 (22M) | 1 | Short budget; beat source-selected checkpoints on all 11 cross-tracker targets in dev |
| `mpnet@16` | all-mpnet-base-v2 (110M) | 16 | Best epoch on Firefox dev for the larger encoder |
| `mpnet@1` | all-mpnet-base-v2 (110M) | 1 | Short budget for the larger encoder |

Shared settings: Firefox training pairs only, in-batch negatives (no hard negatives), symmetric
InfoNCE with scale 20, batch 64, AdamW at 2e-5, 10% warmup, fp16, 128 tokens, summary + first 600
characters of the description, seeds 42, 43 and 44.

Not included on purpose: MPNet at E=4 looked best on the unseen targets in dev, but choosing it
would use target results, so it stays a dev-only observation.

## What is reported

Per configuration, mean and std over seeds of zero-shot and fine-tuned Recall@1/5/10 and MRR, the
Recall@10 gain with a 95% paired bootstrap CI, and the gain on the clean subset (test queries whose
gold report never appears in a training pair).

## Known limitation

Only Firefox has a locked test. The unseen projects (Thunderbird, Spark, VS Code) were evaluated
throughout on up to 1,000 queries sampled from all their queries, so they have no untouched split;
their transfer numbers in the report come from those samples.

## Command

```bash
python scripts/run_test.py --configs minilm@16 minilm@1 mpnet@16 mpnet@1 --seeds 42 43 44 \
    --out results/test_locked.csv --gcs gs://bug-triage-4705-results/results
```
