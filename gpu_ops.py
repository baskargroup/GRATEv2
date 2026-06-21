"""
GPU-accelerated front-half image operations for GRATEv2, with automatic CPU fallback.

The per-image bottlenecks are the repeated box-blur (``blur_iteration`` passes over a
4096x4096 image) and the morphological close/open. These are memory-bound, regular
stencil operations that map well to the GPU. This module provides drop-in replacements
backed by **CuPy** (``cupyx.scipy.ndimage``) when a CUDA device is available, and falls
back to the *exact* original OpenCV implementation otherwise.

Design contract:
- ``use_gpu=False`` (the default) routes to the original ``cv2`` calls, so results are
  bit-identical to the baseline and the regression suite stays green.
- ``use_gpu=True`` uses CuPy when a device is present, else logs once and falls back to
  CPU. The GPU path is a numeric *approximation* of the CPU path (CuPy's border handling
  differs slightly from OpenCV's), so GPU runs are validated against the baseline with a
  tolerance, not bit-exactly — see tests/ and docs/HPC.md.

CuPy is an optional dependency; importing this module never requires it.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger("grate.gpu")

try:  # CuPy is optional — never hard-fail on import.
    import cupy as _cp
    from cupyx.scipy import ndimage as _cndi
    _HAS_CUPY = True
except Exception:  # pragma: no cover - depends on environment
    _cp = None
    _cndi = None
    _HAS_CUPY = False

_GPU_WARNED = False


def cupy_installed() -> bool:
    return _HAS_CUPY


def gpu_available() -> bool:
    """True iff CuPy is importable AND at least one CUDA device is visible."""
    if not _HAS_CUPY:
        return False
    try:
        return _cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # pragma: no cover - driver issues
        return False


def _use_gpu(flag) -> bool:
    """Resolve whether to actually use the GPU, warning once on fallback."""
    global _GPU_WARNED
    want = bool(flag) and str(flag) not in ("0", "False", "false")
    if want and not gpu_available():
        if not _GPU_WARNED:
            log.warning("use_gpu requested but no CuPy/CUDA device available; using CPU.")
            _GPU_WARNED = True
        return False
    return want


def set_device(device: int):
    """Select the active CUDA device for this process (no-op without CuPy/GPU)."""
    if gpu_available() and device is not None:
        _cp.cuda.Device(int(device)).use()


def iterated_box_blur(img, k_size: int, iterations: int, use_gpu=False):
    """`iterations` passes of a `k_size` x `k_size` box blur.

    CPU path is exactly the original ``cv2.blur`` loop (bit-identical baseline).
    GPU path runs the same loop with ``cupyx.scipy.ndimage.uniform_filter``.
    """
    if _use_gpu(use_gpu):
        # Match cv2.blur faithfully: (1) 'mirror' == cv2's default BORDER_REFLECT_101,
        # (2) cv2 works in uint8 and re-quantizes (rounds) after EACH pass, so we round
        # every iteration rather than staying float across all of them. Without this the
        # accumulated drift flips Otsu/skeleton decisions and changes detected counts.
        x = _cp.asarray(img, dtype=_cp.float32)
        for _ in range(iterations):
            x = _cndi.uniform_filter(x, size=k_size, mode="mirror")
            x = _cp.rint(x)
        return _cp.asnumpy(x).astype(img.dtype)
    # CPU fallback — original behavior.
    out = img
    for _ in range(iterations):
        out = cv2.blur(out, (k_size, k_size))
    return out


def morphology(img, k_size: int, op: str, use_gpu=False):
    """Morphological 'close' or 'open' with a k_size square structuring element.

    CPU path is exactly the original ``cv2.morphologyEx`` (bit-identical baseline).
    GPU path uses CuPy grey morphology (equivalent for binary images; border handling
    differs slightly).
    """
    assert op in ("close", "open"), op
    if _use_gpu(use_gpu):
        x = _cp.asarray(img, dtype=_cp.float32)
        size = (k_size, k_size)
        if op == "close":  # dilation then erosion
            x = _cndi.grey_erosion(_cndi.grey_dilation(x, size=size), size=size)
        else:              # erosion then dilation
            x = _cndi.grey_dilation(_cndi.grey_erosion(x, size=size), size=size)
        return _cp.asnumpy(x).astype(img.dtype)
    # CPU fallback — original behavior.
    kernel = np.ones((k_size, k_size), np.uint8)
    mode = cv2.MORPH_CLOSE if op == "close" else cv2.MORPH_OPEN
    return cv2.morphologyEx(img, mode, kernel)


def device_summary() -> str:
    """Human-readable backend summary for logging/CLI."""
    if not _HAS_CUPY:
        return "CuPy not installed (CPU only)"
    try:
        n = _cp.cuda.runtime.getDeviceCount()
        if n == 0:
            return "CuPy installed but no CUDA device (CPU only)"
        props = _cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
        return f"CuPy {_cp.__version__}, {n} CUDA device(s); device0={name}"
    except Exception as e:  # pragma: no cover
        return f"CuPy present, device query failed: {e}"
