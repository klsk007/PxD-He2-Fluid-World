#!/usr/bin/env bash
# source /opt/jhinno/unischeduler/etc/profile.unischeduler
# jsub -q gpu -gpgpu 1 -n 8 -J he2_boiling -o run.out -e run.err bash benchmarks/hpc/he2_boiling.sh
set -euo pipefail
job_id=${JH_JOBID:-${LSB_JOBID:-}}
host=$(hostname -s)
if [[ $host != node* || -z $job_id ]]; then
    echo "Submit via jsub on a GPU compute node." >&2
    exit 1
fi
cd /path/to/hpc_home/running/PxD_MD_World_v010_he2_boiling
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PY=/path/to/hpc_home/apps/mlip-gpu-env/bin/python
echo "Job $job_id on $host at $(date -Is)"
sha256sum -c boiling_source.sha256
"$PY" -u benchmarks/run_he2_boiling_bench.py
"$PY" -u scripts/render_he2_boiling_results.py
sha256sum benchmarks/he2_boiling_benchmark.json benchmarks/he2_boiling_snapshots.npz \
    checkpoints/he2_boiling.pt outputs/he2_boiling_summary.png outputs/he2_boiling_film.gif > results.sha256
echo "Job $job_id finished at $(date -Is)"
