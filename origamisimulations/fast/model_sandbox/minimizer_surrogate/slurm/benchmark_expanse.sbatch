#!/usr/bin/env bash
# One size-stratified design from the paired minimization benchmark on Expanse.

#SBATCH --job-name=cg3b-min-start
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --account=csf126
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=h100:1
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --constraint=lustre
#SBATCH --output=cg3b-min-start-%A_%a.out
#SBATCH --error=cg3b-min-start-%A_%a.err
#SBATCH --export=NONE
#SBATCH --no-requeue

set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Refusing minimization benchmarks outside a Slurm allocation." >&2
    exit 2
fi
if [[ ! "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]]; then
    echo "Submit this benchmark as an array indexed from zero." >&2
    exit 2
fi
if [[ $# -ne 9 ]]; then
    echo "Usage: sbatch $0 CODE_ROOT DATASET CHECKPOINT PANEL FLAGS SIF SIF_SHA256 WORK_ROOT PYTHON" >&2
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
set +u
module load singularitypro/4.1.2
set -u

code_root="$(realpath "$1")"
dataset="$(realpath "$2")"
checkpoint="$(realpath "$3")"
panel="$(realpath "$4")"
flags="$(realpath "$5")"
sif="$(realpath "$6")"
sif_sha256="$7"
work_root="$(realpath -m "$8")"
python="$(realpath "$9")"
runtime="$(command -v singularity)"

[[ -x "${python}" && -x "${runtime}" ]]
[[ "${sif_sha256}" =~ ^[0-9a-f]{64}$ ]]
[[ "$(sha256sum "${sif}" | awk '{print $1}')" == "${sif_sha256}" ]]
panel_count="$(( $(wc -l < "${panel}") - 1 ))"
if (( SLURM_ARRAY_TASK_ID >= panel_count )); then
    echo "Array index ${SLURM_ARRAY_TASK_ID} exceeds ${panel_count} panel rows." >&2
    exit 2
fi
task_name="$(printf '%03d' "${SLURM_ARRAY_TASK_ID}")"
task_root="${work_root}/shards/${task_name}"
if [[ -e "${task_root}" ]]; then
    echo "Refusing reused benchmark shard: ${task_root}" >&2
    exit 2
fi
mkdir -p "${task_root}"
task_panel="${task_root}/panel.tsv"
head -n 1 "${panel}" > "${task_panel}"
sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "${panel}" >> "${task_panel}"
[[ "$(wc -l < "${task_panel}")" -eq 2 ]]

export PYTHONPATH="${code_root}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

"${python}" -m model_sandbox.minimizer_surrogate.benchmark_minimization \
    --dataset "${dataset}" \
    --checkpoint "${checkpoint}" \
    --panel "${task_panel}" \
    --protocol-flags "${flags}" \
    --sif "${sif}" \
    --sif-sha256 "${sif_sha256}" \
    --container-runtime "${runtime}" \
    --out "${task_root}/benchmark" \
    --replicates 3

date -Iseconds > "${task_root}/finished_at.txt"
echo "MINIMIZATION_BENCHMARK_SHARD_DONE ${task_root}"
