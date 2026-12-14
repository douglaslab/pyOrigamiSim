#!/usr/bin/env bash
# Build and validate the pinned surrogate Python environment on an H100 node.

#SBATCH --job-name=cg3b-min-python
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --account=csf126
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=h100:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --constraint=lustre
#SBATCH --output=cg3b-min-python-%j.out
#SBATCH --error=cg3b-min-python-%j.err
#SBATCH --export=NONE
#SBATCH --no-requeue

set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Refusing an environment build outside a Slurm allocation." >&2
    exit 2
fi
if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch $0 CODE_ROOT ENV_ROOT" >&2
    exit 2
fi

if ! type module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
    set +u
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
    set -u
fi
module purge
module load slurm/expanse/23.02.7
module load gpu/0.21.2a
module load gcc/11.5.0/7orsjuv
module load python/3.11.9/gsx2d2b

code_root="$(realpath "$1")"
env_root="$(realpath -m "$2")"
torch_requirements="${code_root}/model_sandbox/minimizer_surrogate/requirements-expanse.txt"
runtime_requirements="${code_root}/model_sandbox/minimizer_surrogate/requirements-runtime.txt"

[[ -s "${torch_requirements}" && -s "${runtime_requirements}" ]]
if [[ -e "${env_root}" ]]; then
    echo "Refusing existing environment root: ${env_root}" >&2
    exit 2
fi
mkdir -p "$(dirname "${env_root}")"

python -m venv "${env_root}"
python_bin="${env_root}/bin/python"
"${python_bin}" -m pip install --upgrade pip
"${python_bin}" -m pip install --requirement "${torch_requirements}"
"${python_bin}" -m pip install --requirement "${runtime_requirements}"
"${python_bin}" -m pip check

"${python_bin}" - <<'PY' > "${env_root}/runtime.txt"
import importlib.metadata
import sys

import gsd
import numpy
import torch

assert torch.cuda.is_available()
device = torch.cuda.get_device_properties(0)
assert device.major >= 9, device
value = torch.arange(16, device="cuda", dtype=torch.float32).square().sum()
torch.cuda.synchronize()
print(sys.version)
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"numpy={numpy.__version__}")
print(f"gsd={importlib.metadata.version('gsd')}")
print(f"device={device.name}")
print(f"sm={device.major}.{device.minor}")
print(f"cuda_smoke={float(value.cpu())}")
PY

"${python_bin}" -m pip freeze --all > "${env_root}/pip-freeze.txt"
sha256sum \
    "${torch_requirements}" \
    "${runtime_requirements}" \
    "${env_root}/runtime.txt" \
    "${env_root}/pip-freeze.txt" \
    > "${env_root}/environment.sha256"
date -Iseconds > "${env_root}/finished_at.txt"
echo "CG3B_SURROGATE_PYTHON_READY ${python_bin}"
