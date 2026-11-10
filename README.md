# Cross-Project Bug Triage

COMS 4705 (NLP) final project, Columbia University, Fall 2026.

**Question.** When we fine-tune a model to find duplicate bug reports on one project, does it learn skills specific to that project, or a general sense of what duplicates look like? We fine-tune on Firefox (Bugzilla) and test on projects the model never saw, from the same tracker family (Thunderbird) and from different trackers (Spark on Jira, VS Code on GitHub).

**Task.** Given a new bug report, rank the project's earlier reports so that its true duplicates come first. Metrics: Recall@k (k = 1, 5, 10) and MRR, with 95% paired bootstrap confidence intervals.

## Pilot results (Nov 10)

Zero-shot baselines, Recall@10 (up to 1,000 queries per project):

| Project | Tracker | Usable queries | BM25 | SBERT (all-MiniLM-L6-v2) |
|---|---|---|---|---|
| Spark | Jira | 262 | 0.62 | 0.60 |
| Firefox | Bugzilla | 2,385 | 0.50 | 0.61 |
| Thunderbird | Bugzilla | 1,918 | 0.47 | 0.53 |
| VS Code | GitHub | 355 | 0.19 | 0.36 |

Recall@10 gain over zero-shot after fine-tuning on Firefox (1 seed):

| Epochs | Firefox (dev) | Thunderbird | Spark | VS Code |
|---|---|---|---|---|
| 1 | +0.05 | +0.09 | +0.06 | +0.09 |
| 8 | +0.13 | +0.11 | +0.05 | +0.09 |

![Training curve](results/pilot/training_curve_seed42.png)

Takeaways so far:
- One epoch helps every project, including other trackers. All 1-epoch gains have 95% CIs above zero.
- With longer training, the source project keeps improving while Jira and GitHub projects plateau. This needs 3 seeds to confirm.
- Retrieval gets harder over time: zero-shot Firefox Recall@10 falls from 0.67 (2020) to 0.49 (2024) as the pool of past reports grows.
- Usable data is much smaller than the dataset's headline numbers, and priority labels are mostly empty, so we focus on duplicate retrieval only.

## Repository layout

```
src/bugtriage/
  data.py      load GitBugs, build duplicate gold sets, temporal splits
  eval.py      shared evaluation: ranks, Recall@k, MRR, bootstrap CIs, BM25, dense scoring
  train.py     contrastive fine-tuning loop (in-batch negatives)
scripts/
  run_baselines.py   BM25 and zero-shot SBERT on every project
  run_curve.py       training curve over epochs and seeds
  plot_curve.py      plot the curve CSV
notebooks/
  00_quickstart.ipynb   run everything in Colab
  01_pilot.ipynb        the original feasibility pilot, with outputs
results/
  pilot/       figures and numbers from the pilot
```

## How to run

### Colab (recommended, free T4 GPU)

Open `notebooks/00_quickstart.ipynb` in Colab (`File > Open notebook > GitHub`), set `Runtime > Change runtime type > T4 GPU`, and run all. Or in any Colab cell:

```
!git clone https://github.com/suminong/cross-project-bug-triage.git
%cd cross-project-bug-triage
!pip -q install -e .
!python scripts/run_baselines.py
!python scripts/run_curve.py --epochs 1 2 4 8 16 --seeds 42 43 44
!python scripts/plot_curve.py results/curve.csv --out results/curve.png
```

The GitBugs data is cloned automatically into `data/gitbugs` on first run (about 120 MB). It is git-ignored.

### Local

```
pip install -e .
python scripts/run_baselines.py --max-queries 300
```

## Rules for everyone

1. **Every number goes through `bugtriage.eval`.** Do not write your own metric code, so all results stay comparable.
2. **Never evaluate on the locked test set.** The newest 10% of source-project queries are held out until the final report. `run_curve.py` asserts this.
3. **Fix seeds and report them.** Use at least 3 seeds for any number that goes in the report.
4. **Commit results as CSV** under `results/<experiment>/`, with the exact command in the commit message.

## Team

| Person | Owns |
|---|---|
| Hong (team lead) | Data splits, evaluation harness, transfer and training-curve experiments, MCP server |
| Member B | Retriever: contrastive fine-tuning, hard negatives, search index |
| Member C | Reranker, prompted LLM baselines, error analysis |

## Data and citation

GitBugs is released under CC BY 4.0 by its authors.

```
@article{patil2025gitbugs,
  title={GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More},
  author={Patil, Avinash},
  journal={arXiv preprint arXiv:2504.09651},
  year={2025}
}
```
