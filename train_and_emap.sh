#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 CONFIG [N_SAMPLES] [N_REPEATS] [--ckpt PATH] [--n N] [--k K]" >&2
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

config_path=$1
shift
n_samples=500
n_repeats=1
checkpoint_path=""
positional_count=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "--ckpt requires a checkpoint path" >&2
                exit 2
            fi
            checkpoint_path=$2
            shift 2
            ;;
        --n)
            if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "--n requires a positive integer" >&2
                exit 2
            fi
            n_samples=$2
            shift 2
            ;;
        --k)
            if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "--k requires a positive integer" >&2
                exit 2
            fi
            n_repeats=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage
            exit 2
            ;;
        *)
            if [[ ! "$1" =~ ^[1-9][0-9]*$ ]] || [[ $positional_count -ge 2 ]]; then
                echo "Unexpected argument: $1" >&2
                usage
                exit 2
            fi
            if [[ $positional_count -eq 0 ]]; then
                n_samples=$1
            else
                n_repeats=$1
            fi
            positional_count=$((positional_count + 1))
            shift
            ;;
    esac
done

repo_root=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$repo_root"

if [[ ! -f "$config_path" ]]; then
    echo "Config file not found: $config_path" >&2
    exit 2
fi

if [[ -z "$checkpoint_path" ]]; then
    if [[ -f .env ]]; then
        set -a
        source .env
        set +a
    fi

    checkpoint_path=$(python - "$config_path" <<'PY'
import json
import os
import sys

with open(sys.argv[1], encoding="utf-8") as config_file:
    config = json.load(config_file)

model = config.get("model", {})
fusion = model.get("fusion", "none")
if model.get("name") == "MirrorUNet":
    model_name = "MirrorUNet"
elif fusion == "intermediate":
    model_name = (
        "IntermediateFusionViTUNet"
        if model.get("encoder", "cnn") == "vit"
        else "IntermediateFusionUNet"
    )
elif fusion == "early_intermediate":
    model_name = "EarlyIntermediateFusionUNet"
else:
    model_name = model.get("name", "Unet")

experiment_name = config.get("logging", {}).get("experiment_name")
fold = config.get("dataset", {}).get("fold", 0)
run_tag = experiment_name or "_".join(
    part
    for part in (
        model_name,
        fusion if fusion != "none" else None,
        f"fold_{fold}",
    )
    if part
)
logging = config.get("logging", {})
checkpoint_dir = logging.get("ckpt_dir") or config.get("ckpt_dir", "ckpts")
print(os.path.join(checkpoint_dir, f"{run_tag}_best_model.pth"))
PY
    )

    python main.py "$config_path"

    if [[ ! -f "$checkpoint_path" ]]; then
        echo "Training completed but the expected checkpoint was not found: $checkpoint_path" >&2
        exit 1
    fi
elif [[ ! -f "$checkpoint_path" ]]; then
    echo "Checkpoint file not found: $checkpoint_path" >&2
    exit 1
fi

python -m src.emap.run \
    --config "$config_path" \
    --ckpt "$checkpoint_path" \
    --n "$n_samples" \
    --k "$n_repeats"
