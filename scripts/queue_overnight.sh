#!/usr/bin/env bash
# Run the remaining experiments one after another on the GCP VM, then shut it down.
# Every run uses --resume and copies results to Cloud Storage after each (seed, epochs) run, so if
# the Spot VM is stopped, start it again and rerun this script: finished runs are skipped.
#
# Usage, inside tmux on the VM:
#   source ~/venv/bin/activate && cd ~/cross-project-bug-triage && bash scripts/queue_overnight.sh
set -u
G=gs://bug-triage-4705-results/results
COMMON="--seeds 42 43 44 --resume --gcs $G"
run() { echo; echo "=== $(date -u +%H:%M) $*"; "$@" || echo "!!! failed: $*"; }

# 1. Template ablation, Firefox source (about 40 min)
run python scripts/run_curve.py --strip-templates --epochs 1 2 4 8 16 $COMMON --out results/curve_notemplate.csv

# 1b. Same Firefox training, evaluated on every GitBugs project (about 45 min). SeaMonkey is the
#     other Mozilla project: if shared templates drive transfer, it should behave like Thunderbird.
run python scripts/run_curve.py --targets thunderbird seamonkey spark cassandra hadoop hbase vscode \
    --epochs 1 2 4 8 16 $COMMON --out results/curve_alltargets.csv

# 2. Weight interpolation between zero-shot and E=16, MiniLM (about 25 min)
run python scripts/run_interpolation.py --model minilm --epochs 16 --alphas 0.25 0.5 0.75 1 $COMMON \
    --out results/interp_minilm_e16.csv

# 3. Template ablation in the reverse direction, Thunderbird source (about 35 min)
run python scripts/run_curve.py --strip-templates --train-project thunderbird --targets firefox spark vscode \
    --epochs 1 2 4 8 16 $COMMON --out results/curve_reverse_notemplate.csv

# 4. A third encoder from another family, trained for retrieval: BGE-small (33M, about 40 min)
run python scripts/run_curve.py --model BAAI/bge-small-en-v1.5 --epochs 1 2 4 8 16 $COMMON \
    --out results/curve_bge.csv

# 5-6. Learning-rate sensitivity: is "longer training specializes" just "more update steps"? (about 35 min each)
run python scripts/run_curve.py --lr 5e-5 --epochs 1 2 4 8 16 $COMMON --out results/curve_lr5e-5.csv
run python scripts/run_curve.py --lr 1e-5 --epochs 1 2 4 8 16 $COMMON --out results/curve_lr1e-5.csv

# 7. Weight interpolation for MPNet (about 1.5-2 h)
run python scripts/run_interpolation.py --model mpnet --epochs 16 --alphas 0.25 0.5 0.75 1 $COMMON \
    --out results/interp_mpnet_e16.csv

# 8. Weight interpolation in the reverse direction, Thunderbird source (about 25 min)
run python scripts/run_interpolation.py --model minilm --train-project thunderbird --targets firefox spark vscode \
    --epochs 16 --alphas 0.25 0.5 0.75 1 $COMMON --out results/interp_reverse_minilm_e16.csv

# 9. Weight interpolation for BGE-small (about 25 min)
run python scripts/run_interpolation.py --model BAAI/bge-small-en-v1.5 --epochs 16 --alphas 0.25 0.5 0.75 1 $COMMON \
    --out results/interp_bge_e16.csv

# 10. Embedding geometry for MPNet, to set beside the MiniLM analysis (about 40 min)
run python scripts/analyze_embeddings.py --model mpnet --epochs 0 1 2 4 8 16 --out results/analysis_embeddings_mpnet.csv
gcloud storage cp -q results/analysis_embeddings_mpnet.csv "$G/" || echo "!!! upload failed"

# 11. A larger model of the BGE family: BGE-base (110M), the same size as MPNet (about 1.5 h)
run python scripts/run_curve.py --model BAAI/bge-base-en-v1.5 --epochs 1 2 4 8 16 $COMMON \
    --out results/curve_bge_base.csv

echo; echo "=== $(date -u +%H:%M) queue finished"
sudo shutdown -h now
