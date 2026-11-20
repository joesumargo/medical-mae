#!/usr/bin/env bash
# Starts train.py in a detached container on a hare machine.
#
# hare only mounts a host folder read/write if it is in your home directory or reserved (`hare reserve`), so
# this script makes sure OUTPUT_DIR is reserved (reserving it, or renewing the reservation that covers it) and
# mounts it as the container's --output_dir.
#
# Usage (from anywhere; extra arguments go to train.py, except --gpus which is set from GPUS):
#   scripts/hare_train.sh
#   GPUS=0,1,2 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh --epochs 300
#   GPUS=0,1 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh \
#       --resume /mnt/fast0/$USER/mae-runs/<run>/checkpoints/latest.pt   # host path, translated for the container
#
# Settings (environment variables):
#   OUTPUT_DIR   host folder for the run folders (default: <repo>/outputs); scratch storage or your home
#   GPUS         host GPU ids as in `hare gpus` (default: 0)
#   DATA_MOUNT   host folder holding the dataset, mounted read-only at the same path (default: /mnt/calabash/private/$USER;
#                hare refuses world-executable private folders, hence the parent of HeiPorSPECTRAL)
#   NAME         container name (default: mae-train)
#   IMAGE        image (default: $USER/medical-mae:latest, built with `hare build -t $USER/medical-mae:latest .`)
#   SHM_SIZE     shared memory for data loaders / NCCL (default: 32g)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs}")"
GPUS="${GPUS:-0}"
DATA_MOUNT="${DATA_MOUNT:-/mnt/calabash/private/$USER}"
NAME="${NAME:-mae-train}"
IMAGE="${IMAGE:-$USER/medical-mae:latest}"
SHM_SIZE="${SHM_SIZE:-32g}"
CONTAINER_OUT=/app/outputs

# --- reserve the output folder ----------------------------------------------------------------------------------
mkdir -p "$OUTPUT_DIR"

# folders you can already mount read/write: the "mounts" section of `hare me` ("  <path> | expire = ..." / "| permanent")
covering=""
while IFS= read -r mount; do
    if [[ "$OUTPUT_DIR" == "$mount" || "$OUTPUT_DIR" == "$mount"/* ]] && (( ${#mount} > ${#covering} )); then
        covering="$mount"
    fi
done < <(hare me | sed -n '/^mounts:/,/^ *=/p' | sed -n 's/^  \(\/[^|]*[^ |]\) *|.*/\1/p')

if [[ -z "$covering" ]]; then
    echo "Reserving $OUTPUT_DIR"
    hare reserve "$OUTPUT_DIR"
elif hare me | grep -qE "^  $covering \| permanent"; then
    echo "$OUTPUT_DIR is within $covering (permanent)"
else
    # renew, so that the reservation does not run out halfway through a long training
    echo "Renewing the reservation of $covering"
    hare extend "$covering"
fi

# --- train.py arguments -----------------------------------------------------------------------------------------
# host GPUs 3,5 are GPUs 0,1 inside the container
n_gpus=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
args=(--gpus "$(seq -s, 0 $((n_gpus - 1)))" --output_dir "$CONTAINER_OUT")
while (( $# )); do
    case "$1" in
        --gpus|--gpus=*) echo "Set the GPUs with GPUS=..., not --gpus" >&2; exit 1 ;;
        --resume)
            ckpt="$(realpath -m "$2")"
            if [[ "$ckpt" != "$OUTPUT_DIR"/* ]]; then
                echo "--resume $2 is not inside OUTPUT_DIR=$OUTPUT_DIR, so the container cannot see it" >&2; exit 1
            fi
            args+=(--resume "$CONTAINER_OUT/${ckpt#"$OUTPUT_DIR"/}"); shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done

env_file=()
[[ -f "$REPO/.env" ]] && env_file=(--env-file "$REPO/.env")

# --- run ----------------------------------------------------------------------------------------------------------
hare run -d --name "$NAME" --gpus "\"device=$GPUS\"" -u "$(id -u):$(id -g)" --shm-size "$SHM_SIZE" \
    "${env_file[@]}" -e HOST_OUTPUT_DIR="$OUTPUT_DIR" \
    -v "$DATA_MOUNT:$DATA_MOUNT:ro" \
    -v "$OUTPUT_DIR:$CONTAINER_OUT" \
    "$IMAGE" "${args[@]}"

echo "Started $NAME (GPUs $GPUS, output $OUTPUT_DIR). Follow with: hare logs -f $NAME"
