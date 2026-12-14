#!/bin/bash -l
# Prepare, train, and evaluate the CG3B surrogate on REPACSS H100.

#SBATCH --job-name=cg3b-min-surrogate
#SBATCH --partition=h100
#SBATCH --account=DOUGLASLAB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=cg3b-min-surrogate-%j.out
#SBATCH --error=cg3b-min-surrogate-%j.err
#SBATCH --export=NONE
#SBATCH --no-requeue

set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Refusing model work outside a Slurm allocation." >&2
    exit 2
fi
if [[ $# -ne 5 ]]; then
    echo "Usage: sbatch $0 CODE_ROOT CAMPAIGN_ROOT WORK_ROOT PYTHON complete|interim" >&2
    exit 2
fi

code_root="$(realpath "$1")"
campaign_root="$(realpath "$2")"
work_root="$(realpath -m "$3")"
python="$(realpath "$4")"
dataset_scope="$5"
dataset="${work_root}/dataset"
training="${work_root}/training"
evaluation="${work_root}/evaluation"
panel="${work_root}/benchmark_panel.tsv"

[[ -x "${python}" ]]
[[ -s "${code_root}/model_sandbox/minimizer_surrogate/train.py" ]]
[[ -s "${campaign_root}/data/all_sources_manifest.tsv" ]]
if [[ "${dataset_scope}" != complete && "${dataset_scope}" != interim ]]; then
    echo "Dataset scope must be complete or interim." >&2
    exit 2
fi
if [[ -e "${work_root}" ]]; then
    echo "Refusing nonempty/reused work root: ${work_root}" >&2
    exit 2
fi
mkdir -p "${work_root}"

export PYTHONPATH="${code_root}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

"${python}" - <<'PY'
import importlib.metadata
import numpy
import torch

assert torch.cuda.is_available()
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"numpy={numpy.__version__} gsd={importlib.metadata.version('gsd')}")
print(torch.cuda.get_device_name())
PY

sha256sum \
    "${campaign_root}/data/all_sources_manifest.tsv" \
    "${code_root}/model_sandbox/minimizer_surrogate/data.py" \
    "${code_root}/model_sandbox/minimizer_surrogate/model.py" \
    "${code_root}/model_sandbox/minimizer_surrogate/prepare_dataset.py" \
    "${code_root}/model_sandbox/minimizer_surrogate/train.py" \
    > "${work_root}/inputs.sha256"

prepare_args=(
    --campaign-root "${campaign_root}"
    --out "${dataset}"
)
if [[ "${dataset_scope}" == interim ]]; then
    prepare_args+=(--allow-incomplete-campaign)
fi
"${python}" -m model_sandbox.minimizer_surrogate.prepare_dataset \
    "${prepare_args[@]}"

"${python}" -m model_sandbox.minimizer_surrogate.train \
    --dataset "${dataset}/dataset.json" \
    --out "${training}"

"${python}" -m model_sandbox.minimizer_surrogate.evaluate \
    --dataset "${dataset}/dataset.json" \
    --checkpoint "${training}/best.pt" \
    --out "${evaluation}" \
    --split test

"${python}" -m model_sandbox.minimizer_surrogate.select_benchmark \
    --dataset "${dataset}/dataset.json" \
    --out "${panel}" \
    --designs 12

date -Iseconds > "${work_root}/finished_at.txt"
echo "MODEL_WORK_DONE ${work_root} scope=${dataset_scope}"
