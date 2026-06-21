#!/bin/bash
#SBATCH --job-name=grate-multigpu
#SBATCH --partition=gpu              # NOVA GPU partition (adjust to your cluster)
#SBATCH --nodes=2                    # request 2 GPU nodes
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2                 # 2 GPUs per node  -> 4 GPUs total
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=grate-%j.out

# ---------------------------------------------------------------------------
# Two ways to use GRATEv2 across multiple GPUs on an HPC cluster (e.g. NOVA):
#
#  (A) THIS allocation as the worker pool (simplest): run_multigpu.py --backend local
#      round-robins images across the GPUs visible inside this single allocation.
#      Good when all requested GPUs are in one job (use --nodes=1 --gres=gpu:N for a
#      single node, or srun per node for multi-node — see (B) for true multi-node fan-out).
#
#  (B) dask-jobqueue SLURMCluster (true multi-node, elastic): run from a LOGIN node
#      (NOT inside sbatch) with --backend slurm; it submits its own single-GPU SLURM
#      jobs and fans out across the cluster. See docs/HPC.md.
#
# This script demonstrates (A) for a 2-node x 2-GPU = 4-GPU allocation. Because a single
# `srun` step with --backend local only sees one node's GPUs, we launch one task per node
# and let each process its shard; for a quick start, set --nodes=1 --gres=gpu:N instead.
# ---------------------------------------------------------------------------

module purge
module load cuda                     # match the CuPy wheel (cupy-cuda12x <-> CUDA 12)
source activate gratev2              # or: conda activate gratev2

cd "$SLURM_SUBMIT_DIR"

echo "Node: $(hostname)  GPUs visible: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# Single-node form (recommended quick start): request one node with N GPUs and run:
python run_multigpu.py example.cfg --backend local --verbose

# Multi-node form (B) is launched from a login node instead, e.g.:
#   python run_multigpu.py example.cfg --backend slurm --workers 4 \
#       --slurm-partition gpu --slurm-gres gpu:1 --slurm-cores 8 \
#       --slurm-mem 32GB --slurm-time 02:00:00 \
#       --slurm-prologue "module load cuda" --slurm-prologue "source activate gratev2"
