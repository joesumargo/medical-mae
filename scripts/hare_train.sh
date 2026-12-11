#!/usr/bin/env bash
# Starts train.py in a detached container on a hare machine.
#
# hare only mounts a host folder if it is in your home directory or reserved (`hare reserve`), so this script
# makes sure OUTPUT_DIR and configs/ are reserved (reserving them, or renewing the reservation that covers them).
# OUTPUT_DIR is mounted as the container's --output_dir; configs/ is mounted read-only over the configs baked into
# the image, so config edits and new configs need no rebuild (only code changes do).
#
# Usage (from anywhere; extra arguments go to train.py, except --gpus and --model_config_*, set from GPUS / CONFIG):
#   scripts/hare_train.sh                                 # configs/default.yaml, container mae-train-default
#   CONFIG=large GPUS=0,1 scripts/hare_train.sh           # configs/large.yaml,   container mae-train-large
#   GPUS=0,1,2 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh --epochs 300
#   GPUS=0,1 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh \
#       --resume /mnt/fast0/$USER/mae-runs/<run>/checkpoints/latest.pt   # host path, translated for the container
#       (--restart_from <checkpoint> is translated the same way)
#
# Settings (environment variables):
#   CONFIG       config in configs/, without .yaml (default: default)
#   OUTPUT_DIR   host folder for the run folders (default: <repo>/outputs); scratch storage or your home
#   GPUS         host GPU ids as in `hare gpus` (default: 0)
#   DATA_MOUNT   host folder holding the dataset, mounted read-only at the same path (default: /mnt/calabash/private/$USER;
#                hare refuses world-executable private folders, hence the parent of HeiPorSPECTRAL)
#   NAME         container name (default: mae-train-$CONFIG)
#   IMAGE        image (default: $USER/medical-mae:latest, built with `hare build -t $USER/medical-mae:latest .`)
#   SHM_SIZE     shared memory for data loaders / NCCL (default: 32g)
#   L1_CACHE     local copy of the L1 cubes (scripts/cache_l1.sh), mounted read-only at the same path; set
#                DATASET.l1_dir to the same folder in the config (default: /mnt/faster0/$USER/HeiPorSPECTRAL_L1, as in
#                configs/default.yaml; L1_CACHE= with an empty value mounts none, then set DATASET.l1_dir: null)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs}")"
GPUS="${GPUS:-0}"
CONFIG="${CONFIG:-default}"
CONFIG="${CONFIG%.yaml}"
DATA_MOUNT="${DATA_MOUNT:-/mnt/calabash/private/$USER}"
NAME="${NAME:-mae-train-$CONFIG}"
IMAGE="${IMAGE:-$USER/medical-mae:latest}"
SHM_SIZE="${SHM_SIZE:-32g}"
L1_CACHE="${L1_CACHE-/mnt/faster0/$USER/HeiPorSPECTRAL_L1}"  # L1_CACHE= (empty) mounts no cache
L1_CACHE="${L1_CACHE:+$(realpath -m "$L1_CACHE")}"
CONTAINER_OUT=/app/outputs
CONFIG_DIR="$REPO/configs"
CONTAINER_CONFIGS=/app/configs

if [[ ! -f "$CONFIG_DIR/$CONFIG.yaml" ]]; then
    echo "No config $CONFIG_DIR/$CONFIG.yaml. Available: $(cd "$CONFIG_DIR" && ls *.yaml | sed 's/\.yaml$//' | xargs)" >&2
    exit 1
fi

# --- reserve the mounted folders -------------------------------------------------------------------------------
# folders you can already mount: the "mounts" section of `hare me` ("  <path> | expire = ..." / "| permanent")
hare_mounts="$(hare me | sed -n '/^mounts:/,/^ *=/p')"

ensure_reserved() {  # reserve $1, or renew the reservation that covers it
    local dir="$1" covering="" mount
    while IFS= read -r mount; do
        if [[ "$dir" == "$mount" || "$dir" == "$mount"/* ]] && (( ${#mount} > ${#covering} )); then
            covering="$mount"
        fi
    done < <(sed -n 's/^  \(\/[^|]*[^ |]\) *|.*/\1/p' <<< "$hare_mounts")

    if [[ -z "$covering" ]]; then
        echo "Reserving $dir"
        hare reserve "$dir"
    elif grep -qE "^  $covering \| permanent" <<< "$hare_mounts"; then
        echo "$dir is within $covering (permanent)"
    else
        # renew, so that the reservation does not run out halfway through a long training
        echo "Renewing the reservation of $covering"
        hare extend "$covering"
    fi
}

mkdir -p "$OUTPUT_DIR"
ensure_reserved "$OUTPUT_DIR"
ensure_reserved "$CONFIG_DIR"
cache_mount=()
if [[ -n "$L1_CACHE" ]]; then
    [[ -d "$L1_CACHE" ]] || { echo "L1_CACHE=$L1_CACHE does not exist (run scripts/cache_l1.sh)" >&2; exit 1; }
    ensure_reserved "$L1_CACHE"
    cache_mount=(-v "$L1_CACHE:$L1_CACHE:ro")
fi

# --- train.py arguments -----------------------------------------------------------------------------------------
# host GPUs 3,5 are GPUs 0,1 inside the container
n_gpus=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
args=(--gpus "$(seq -s, 0 $((n_gpus - 1)))" --output_dir "$CONTAINER_OUT"
      --model_config_dir "$CONTAINER_CONFIGS" --model_config_name "$CONFIG.yaml")
while (( $# )); do
    case "$1" in
        --gpus|--gpus=*) echo "Set the GPUs with GPUS=..., not --gpus" >&2; exit 1 ;;
        --model_config_*) echo "Set the config with CONFIG=<name in configs/>, not $1" >&2; exit 1 ;;
        --resume|--restart_from)
            ckpt="$(realpath -m "$2")"
            if [[ "$ckpt" != "$OUTPUT_DIR"/* ]]; then
                echo "$1 $2 is not inside OUTPUT_DIR=$OUTPUT_DIR, so the container cannot see it" >&2; exit 1
            fi
            args+=("$1" "$CONTAINER_OUT/${ckpt#"$OUTPUT_DIR"/}"); shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done

env_file=()
[[ -f "$REPO/.env" ]] && env_file=(--env-file "$REPO/.env")

# --- run ----------------------------------------------------------------------------------------------------------
hare run -d --name "$NAME" --gpus "\"device=$GPUS\"" -u "$(id -u):$(id -g)" --shm-size "$SHM_SIZE" \
    "${env_file[@]}" -e HOST_OUTPUT_DIR="$OUTPUT_DIR" \
    -v "$DATA_MOUNT:$DATA_MOUNT:ro" "${cache_mount[@]}" \
    -v "$OUTPUT_DIR:$CONTAINER_OUT" \
    -v "$CONFIG_DIR:$CONTAINER_CONFIGS:ro" \
    "$IMAGE" "${args[@]}"

echo "Started $NAME (config $CONFIG, GPUs $GPUS, output $OUTPUT_DIR). Follow with: hare logs -f $NAME"
