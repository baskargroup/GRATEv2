# GPU acceleration & multi-GPU / HPC (NOVA)

GRATEv2 processes each micrograph independently, so it scales two ways:

1. **Intra-image GPU** — accelerate the per-image front-half ops (`gpu_ops.py`).
2. **Image-level multi-GPU** — fan images out across many GPUs / nodes (`run_multigpu.py`).

The big win for throughput is **#2** (near-linear in #GPUs); **#1** gives a modest
per-image speedup. Both preserve the detection result.

## TL;DR

```bash
# one node, all visible GPUs, GPU-accelerated:
python run_multigpu.py example.cfg --backend local

# HPC: 8 single-GPU SLURM workers across the cluster (run from a LOGIN node):
python run_multigpu.py example.cfg --backend slurm --workers 8 \
    --slurm-partition gpu --slurm-gres gpu:1 --slurm-cores 8 --slurm-mem 32GB \
    --slurm-time 02:00:00 \
    --slurm-prologue "module load cuda" --slurm-prologue "source activate gratev2"
```

## 1. Intra-image GPU acceleration (`gpu_ops.py`)

Enabled per run (config `use_gpu = 1`, or automatically by `run_multigpu.py` unless
`--no-gpu`). Requires CuPy (`pip install -r requirements-gpu.txt`, matching the node's
CUDA version: `cupy-cuda12x` for CUDA 12). Without CuPy/GPU it transparently falls back
to CPU, so the default behavior is unchanged.

**Measured on an RTX 4070 SUPER (CUDA 12), 4096×4096 image** (`python tests/benchmark_gpu.py`):

| op | CPU | GPU | speedup | numeric parity |
|----|-----|-----|---------|----------------|
| iterated box blur (k=19, ×20) | ~170 ms | ~84 ms | **2.0×** | **bit-exact** vs cv2 |
| morphology close/open (k=15) | ~7 ms | ~41 ms | 0.2× (slower) | bit-exact |

Findings, applied honestly:
- **Blur is GPU-accelerated in the pipeline** (the real front-half cost). To stay
  numerically faithful to `cv2.blur` it uses `mode='mirror'` (= cv2 `BORDER_REFLECT_101`)
  and re-rounds to uint8 each pass; without that, accumulated drift flips Otsu/skeleton
  decisions and *changes the detected crystal count* (we saw 12 vs 13). With the fix, a
  full GPU run reproduces the CPU baseline **exactly** (13 crystals, mean IoU 0.585111).
- **Morphology stays on CPU**: for these kernel sizes OpenCV's SIMD morphology is already
  faster than the GPU (transfer + cupyx grey-morphology overhead dominate). `gpu_ops.morphology`
  remains available/benchmarked for larger kernels or datacenter GPUs (e.g. A100 on NOVA).
- **Skeletonization is the residual per-image CPU cost** and is poorly GPU-served — which
  is exactly why image-level parallelism (below) is the primary throughput lever.

## 2. Image-level multi-GPU (`run_multigpu.py`)

Replaces `main.py`'s single-node `ProcessPoolExecutor` with one image per worker, one
GPU per worker. Output layout (`version_N/CSV`, `Images`, overall CSV) is identical to
`main.py`, and results match the CPU baseline within tolerance.

**`--backend local`** — multiprocessing on one node; images round-robin across the GPUs
given by `--gpus 0,1,...` (default: all visible). Workers select their device via
`cupy.cuda.Device`. Cap workers to #GPUs to avoid oversubscription.

**`--backend slurm`** — `dask-jobqueue` `SLURMCluster`; each worker is a single-GPU SLURM
job, so the run fans out across multiple nodes. Launch from a **login node**; it submits
its own jobs. Requires `dask-jobqueue` + `distributed` (in `requirements-gpu.txt`).

## NOVA setup

```bash
# one-time: GPU-capable env on NOVA
module load miniconda3            # or the cluster's conda module
conda env create -f environment-baseline.yml
conda activate gratev2
module load cuda                  # note the CUDA major version
pip install -r requirements-gpu.txt     # pick cupy-cuda12x / cupy-cuda11x to match
# (optional, Linux-only) wider GPU image ops:
#   conda install -c rapidsai -c conda-forge cucim

# verify the GPU backend is seen:
python -c "import gpu_ops; print(gpu_ops.device_summary())"
```

Request **2+ GPU nodes** either via `sbatch slurm/grate_multigpu.slurm` (edit
`--partition`, `--nodes`, `--gres`, `--account`) for the single-allocation form, or via
the `--backend slurm` login-node form above for elastic multi-node fan-out.

### Scaling expectations

Throughput is ~linear in the number of GPUs because images are independent. The per-GPU
cost is dominated by CPU skeletonization + the (GPU-accelerated) blur, so the practical
recommendation is: **scale out across GPUs first**, and use the intra-image GPU blur as a
secondary per-worker speedup. Benchmark the full multi-node speedup on NOVA with the
larger production image sets (the bundled 6-image example is too small to show scaling).
