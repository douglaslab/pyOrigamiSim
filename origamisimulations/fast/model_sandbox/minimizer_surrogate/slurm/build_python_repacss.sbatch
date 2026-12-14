#!/bin/bash -l
# Build and validate the pinned surrogate Python environment on REPACSS H100.

#SBATCH --job-name=cg3b-min-python
#SBATCH --partition=h100
#SBATCH --account=douglaslab
#SBATCH --qos=douglaslab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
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
if [[ $# -ne 3 ]]; then
    echo "Usage: sbatch $0 CODE_ROOT ENV_ROOT MICROMAMBA" >&2
    exit 2
fi

code_root="$(realpath "$1")"
env_root="$(realpath -m "$2")"
micromamba="$(realpath "$3")"
torch_requirements="${code_root}/model_sandbox/minimizer_surrogate/requirements-expanse.txt"
runtime_requirements="${code_root}/model_sandbox/minimizer_surrogate/requirements-runtime.txt"
mamba_root="${env_root}.mamba-root"

[[ -x "${micromamba}" ]]
[[ -s "${torch_requirements}" && -s "${runtime_requirements}" ]]
if [[ -e "${env_root}" || -e "${mamba_root}" ]]; then
    echo "Refusing existing environment or mamba root: ${env_root}" >&2
    exit 2
fi
mkdir -p "$(dirname "${env_root}")"
export MAMBA_ROOT_PREFIX="${mamba_root}"

"${micromamba}" create --yes --prefix "${env_root}" \
    --channel conda-forge \
    python=3.11 pip
python_bin="${env_root}/bin/python"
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

"${micromamba}" list --prefix "${env_root}" --explicit \
    > "${env_root}/conda-explicit.txt"
"${python_bin}" -m pip freeze --all > "${env_root}/pip-freeze.txt"
sha256sum \
    "${micromamba}" \
    "${torch_requirements}" \
    "${runtime_requirements}" \
    "${env_root}/runtime.txt" \
    "${env_root}/conda-explicit.txt" \
    "${env_root}/pip-freeze.txt" \
    > "${env_root}/environment.sha256"
date -Iseconds > "${env_root}/finished_at.txt"
echo "CG3B_SURROGATE_PYTHON_READY ${python_bin}"
