#!/usr/bin/env bash
# Remakes the test and unseen embeddings from a checkpoint and then executes the evaluation notebook end to end.
# Meant to run unattended in screen:
#
#   screen -S eval scripts/run_evaluation.sh        # detach with Ctrl-a d, reattach with: screen -r eval
#
# Settings (environment variables):
#   CKPT       checkpoint to embed with (default: latest.pt of the small MAE run)
#   GPU_TEST   GPU for the test split (default 1)
#   GPU_UNSEEN GPU for the unseen split (default 2)
#   BATCH_SIZE windows per forward pass (default 512)
#
# The checkpoint is copied first, because training keeps overwriting latest.pt, and both splits must come from the
# same weights. Logs are written to logs/evaluation_<timestamp>/. The executed notebook is saved next to the
# original as evaluation.executed.ipynb (+ .html), so the original notebook is never modified.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

CKPT="${CKPT:-/mnt/fast0/js4299/mae-runs/2026-11-20_14-33-56_mercurial-rat-399_e56f6c9d/checkpoints/latest.pt}"
GPU_TEST="${GPU_TEST:-1}"
GPU_UNSEEN="${GPU_UNSEEN:-2}"
BATCH_SIZE="${BATCH_SIZE:-512}"
PY="$REPO/.venv/bin/python"
export PATH="$REPO/.venv/bin:$PATH"

STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="$REPO/logs/evaluation_$STAMP"
mkdir -p "$LOG_DIR" "$REPO/embeddings"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/main.log"; }

# --- 1. freeze the checkpoint -----------------------------------------------------------------------------------
SNAPSHOT="$REPO/embeddings/checkpoint_$STAMP.pt"
for attempt in 1 2 3; do
    cp "$CKPT" "$SNAPSHOT"
    # a copy taken while training writes the file would not load; retry in that case
    if epoch="$("$PY" -c "import torch, sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$SNAPSHOT" 2>/dev/null)"; then
        break
    fi
    log "checkpoint copy unreadable (attempt $attempt), retrying in 60 s"; epoch=""; sleep 60
done
[[ -n "$epoch" ]] || { log "could not read $CKPT"; exit 1; }
log "checkpoint $CKPT (epoch $epoch) frozen as $SNAPSHOT"

# --- 2. embeddings: test and unseen in parallel on two GPUs ------------------------------------------------------
infer() {  # split gpu
    CUDA_VISIBLE_DEVICES="$2" "$PY" -u -m scripts.infer --ckpt "$SNAPSHOT" --split "$1" \
        --out_dir "embeddings/$1" --batch_size "$BATCH_SIZE" --overwrite > "$LOG_DIR/infer_$1.log" 2>&1
}
log "embedding test on GPU $GPU_TEST and unseen on GPU $GPU_UNSEEN (logs: $LOG_DIR/infer_*.log)"
infer test "$GPU_TEST" & pid_test=$!
infer unseen "$GPU_UNSEEN" & pid_unseen=$!

# progress line until both are done
while kill -0 "$pid_test" 2>/dev/null || kill -0 "$pid_unseen" 2>/dev/null; do
    printf '\r[%s] test: %-40s unseen: %-40s' "$(date +%T)" \
        "$(grep -o '^\[[0-9]*/[0-9]*\]' "$LOG_DIR/infer_test.log" 2>/dev/null | tail -1)" \
        "$(grep -o '^\[[0-9]*/[0-9]*\]' "$LOG_DIR/infer_unseen.log" 2>/dev/null | tail -1)"
    sleep 30
done
echo
status=0
wait "$pid_test" || { log "test inference FAILED, see $LOG_DIR/infer_test.log"; status=1; }
wait "$pid_unseen" || { log "unseen inference FAILED, see $LOG_DIR/infer_unseen.log"; status=1; }
(( status == 0 )) || exit 1
log "embeddings done: $(ls embeddings/test | wc -l) test, $(ls embeddings/unseen | wc -l) unseen"

# --- 3. evaluation notebook ---------------------------------------------------------------------------------------
# scoring is cached per image (by embedding mtime), so re-running after an interruption resumes where it stopped
NB="$REPO/scripts/visualisation/evaluation.ipynb"
# 3a. the scoring cells (everything up to and including the htc cell) as a plain script, so their progress is
#     visible live here; nbconvert only shows cell output once the whole notebook has finished
"$PY" - "$NB" "$LOG_DIR/scoring.py" <<'EOF'
import json, sys
cells = [c for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"]
end = next(i for i, c in enumerate(cells) if "score_image_htc" in "".join(c["source"]))
open(sys.argv[2], "w").write("\n\n".join("".join(c["source"]) for c in cells[: end + 1]))
EOF
log "scoring (k-means, HDBSCAN, htc), live output below and in $LOG_DIR/scoring.log"
(cd scripts/visualisation && CUDA_VISIBLE_DEVICES="$GPU_TEST" MPLBACKEND=Agg "$PY" -u "$LOG_DIR/scoring.py") 2>&1 \
    | tee "$LOG_DIR/scoring.log"

# 3b. the full notebook, which now reads every score from the cache
log "executing the full notebook"
CUDA_VISIBLE_DEVICES="$GPU_TEST" jupyter nbconvert --to notebook --execute "$NB" \
    --output evaluation.executed.ipynb --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 2>&1 | tee "$LOG_DIR/notebook.log"
jupyter nbconvert --to html "$REPO/scripts/visualisation/evaluation.executed.ipynb" 2>&1 | tee -a "$LOG_DIR/notebook.log"

log "all done: scripts/visualisation/evaluation.executed.ipynb (+ .html), embeddings from epoch $epoch"
