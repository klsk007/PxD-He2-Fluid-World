#!/usr/bin/env bash
# From /path/to/hpc_home/running/PxD_MD_World_v010_he2_counterflow_3d/
# source /opt/jhinno/unischeduler/etc/profile.unischeduler
# jsub -q gpu -gpgpu 1 -n 8 -J he2_cf3d -o run.out -e run.err bash benchmarks/hpc/he2_counterflow_3d.sh
set -euo pipefail
job_id=${JH_JOBID:-${LSB_JOBID:-}}
host=$(hostname -s)
if [[ $host != node* || -z $job_id ]]; then
    echo "Submit via jsub to a GPU compute node." >&2
    exit 1
fi
cd /path/to/hpc_home/running/PxD_MD_World_v010_he2_counterflow_3d
PY=/path/to/hpc_home/apps/mlip-gpu-env/bin/python
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p checkpoints outputs
echo "Job $job_id on $host at $(date -Is)"
sha256sum -c counterflow_source.sha256
"$PY" -u - <<'PY'
import sys
import torch
import matplotlib
import PIL
assert torch.cuda.is_available()
print(sys.executable, torch.__version__, "CUDA", torch.version.cuda)
print(torch.cuda.get_device_name(0), "matplotlib", matplotlib.__version__, "Pillow", PIL.__version__)
PY
"$PY" -u benchmarks/run_he2_counterflow_3d_bench.py
"$PY" -u scripts/render_he2_counterflow_3d_results.py
sha256sum benchmarks/he2_counterflow_3d_benchmark.json benchmarks/he2_counterflow_3d_snapshots.npz \
    checkpoints/he2_counterflow_3d.pt outputs/he2_counterflow_3d_summary.png \
    outputs/he2_counterflow_3d_t2.gif > results.sha256
echo "Job $job_id finished at $(date -Is)"
