#!/usr/bin/env bash
# Combine completed per-design benchmark shards and estimate uncertainty.

#SBATCH --job-name=cg3b-min-summary
#SBATCH --partition=gpu-shared
#SBATCH --qos=gpu-shared-normal
#SBATCH --account=csf126
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --constraint=lustre
#SBATCH --output=cg3b-min-summary-%j.out
#SBATCH --error=cg3b-min-summary-%j.err
#SBATCH --export=NONE
#SBATCH --no-requeue

set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Refusing benchmark analysis outside a Slurm allocation." >&2
    exit 2
fi
if [[ $# -ne 5 ]]; then
    echo "Usage: sbatch $0 CODE_ROOT BENCHMARK_ROOT PANEL SUMMARY_ROOT PYTHON" >&2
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

code_root="$(realpath "$1")"
benchmark_root="$(realpath "$2")"
panel="$(realpath "$3")"
summary_root="$(realpath -m "$4")"
python="$(realpath "$5")"

[[ -x "${python}" ]]
[[ -d "${benchmark_root}/shards" ]]
[[ -s "${panel}" ]]
if [[ -e "${summary_root}" ]]; then
    echo "Refusing reused summary root: ${summary_root}" >&2
    exit 2
fi

export PYTHONPATH="${code_root}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

"${python}" -m model_sandbox.minimizer_surrogate.summarize_benchmark \
    --benchmark-root "${benchmark_root}" \
    --panel "${panel}" \
    --out "${summary_root}"

date -Iseconds > "${summary_root}/finished_at.txt"
echo "MINIMIZATION_BENCHMARK_SUMMARY_DONE ${summary_root}"
