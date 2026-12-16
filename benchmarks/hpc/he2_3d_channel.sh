#!/usr/bin/env bash
# From /path/to/hpc_home/running/PxD_MD_World_v010_he2_3d_channel/
# source /opt/jhinno/unischeduler/etc/profile.unischeduler
# jsub -q gpu -gpgpu 1 -n 8 -J he2_3d_channel -o run.out -e run.err bash benchmarks/hpc/he2_3d_channel.sh
set -euo pipefail
job_id=${JH_JOBID:-${LSB_JOBID:-}}
host=$(hostname -s)
if [[ $host != node* || -z $job_id ]]; then
    echo "Run via jsub on a GPU compute node." >&2
    exit 1
fi
echo "Job $job_id on $host at $(date -Is)"
R=/path/to/hpc_home/running
PY=/path/to/hpc_home/apps/mlip-gpu-env/bin/python
cd "$R/PxD_MD_World_v010_he2_3d_channel"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p benchmarks checkpoints outputs
sha256sum -c m4_source.sha256

"$PY" -u - <<'PY'
import sys
import torch
import matplotlib
import PIL

print(sys.executable, torch.__version__, "CUDA", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA unavailable in scheduled job"
print(torch.cuda.get_device_name(0), "matplotlib", matplotlib.__version__, "Pillow", PIL.__version__)
PY

# Probe the Hyd81 packages separately so they cannot override the He II environment.
eq="$R/eqv3_nep_v1"
deps="$R/Gemini_xbridge/release_v211check/wheel_test:$R/pxd_v1check.6bgbpd5y/native"
deps="$deps:$eq/src_repo/src:$eq/src_repo:$R/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval"
for package in fairchem edengnn; do
    PYTHONPATH="$deps:$eq/venv/lib/python3.10/site-packages" "$PY" -u -c 'import importlib,sys; print(sys.argv[1], importlib.import_module(sys.argv[1]).__path__)' "$package" || echo "Optional Hyd81 dependency unavailable: $package"
done

"$PY" -u benchmarks/run_he2_3d_channel_bench.py
"$PY" -u scripts/render_he2_3d_channel_results.py
sha256sum benchmarks/he2_3d_channel_benchmark.json benchmarks/he2_3d_channel_snapshots.npz \
    checkpoints/he2_3d_channel.pt outputs/he2_3d_channel_summary.png \
    outputs/he2_3d_channel_quench.gif > results.sha256
echo "Job $job_id finished at $(date -Is)"
