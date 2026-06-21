"""
GPU vs CPU micro-benchmark for the GRATEv2 front-half ops (gpu_ops).

Measures wall-clock speedup and numeric agreement of the iterated box blur and the
morphological close/open on a real 4096x4096 micrograph. The GPU path is an
approximation of the CPU path (border handling differs), so we report the max/mean
absolute pixel difference rather than asserting bit-equality.

    python tests/benchmark_gpu.py [path/to/image]    # default: a bundled validation image
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import gpu_ops  # noqa: E402

DEFAULT_IMG = REPO_ROOT / "Example/validation/input/FoilHole_21830259_Data_21829764_21829765_20200122_1115.png"


def _time(fn, repeat=3):
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def main():
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMG
    img = cv2.imread(str(img_path), 0)
    print(f"Backend: {gpu_ops.device_summary()}")
    print(f"Image:   {img_path.name}  shape={img.shape} dtype={img.dtype}\n")

    if not gpu_ops.gpu_available():
        print("No GPU available — nothing to compare. (gpu_ops falls back to CPU.)")
        return

    k_blur, iters = 19, 20          # representative of BO_200Evals.cfg
    k_morph = 15

    # warm up the GPU (first call includes context + kernel compilation)
    gpu_ops.iterated_box_blur(img, k_blur, 2, use_gpu=True)
    gpu_ops.morphology(img, k_morph, "close", use_gpu=True)

    def report(name, cpu_fn, gpu_fn):
        cpu, t_cpu = _time(cpu_fn)
        gpu, t_gpu = _time(gpu_fn)
        d = np.abs(cpu.astype(np.float64) - gpu.astype(np.float64))
        print(f"{name}")
        print(f"  CPU {t_cpu*1000:8.1f} ms   GPU {t_gpu*1000:8.1f} ms   speedup {t_cpu/t_gpu:5.1f}x")
        print(f"  pixel diff: max={d.max():.3f} mean={d.mean():.4f} "
              f"(<1 => sub-quantization agreement)\n")

    report(f"iterated_box_blur(k={k_blur}, iters={iters})",
           lambda: gpu_ops.iterated_box_blur(img, k_blur, iters, use_gpu=False),
           lambda: gpu_ops.iterated_box_blur(img, k_blur, iters, use_gpu=True))

    report(f"morphology close (k={k_morph})",
           lambda: gpu_ops.morphology(img, k_morph, "close", use_gpu=False),
           lambda: gpu_ops.morphology(img, k_morph, "close", use_gpu=True))

    report(f"morphology open (k={k_morph})",
           lambda: gpu_ops.morphology(img, k_morph, "open", use_gpu=False),
           lambda: gpu_ops.morphology(img, k_morph, "open", use_gpu=True))


if __name__ == "__main__":
    main()
