"""
Tests for gpu_ops: the CPU fallback must be bit-identical to the original cv2 calls
(so the default pipeline is unchanged), and when a GPU is present the GPU path must
match the CPU path closely enough to preserve detection.
"""
import cv2
import numpy as np
import pytest

import gpu_ops


@pytest.fixture(scope="module")
def img():
    rng = np.random.RandomState(0)
    return rng.randint(0, 256, size=(256, 256), dtype=np.uint8)


def test_backend_queries_do_not_raise():
    assert isinstance(gpu_ops.cupy_installed(), bool)
    assert isinstance(gpu_ops.gpu_available(), bool)
    assert isinstance(gpu_ops.device_summary(), str)


def test_cpu_fallback_blur_matches_cv2(img):
    # use_gpu=False must reproduce the exact original cv2.blur loop.
    got = gpu_ops.iterated_box_blur(img, 19, 20, use_gpu=False)
    expected = img
    for _ in range(20):
        expected = cv2.blur(expected, (19, 19))
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("op,mode", [("close", cv2.MORPH_CLOSE), ("open", cv2.MORPH_OPEN)])
def test_cpu_fallback_morphology_matches_cv2(img, op, mode):
    got = gpu_ops.morphology(img, 15, op, use_gpu=False)
    expected = cv2.morphologyEx(img, mode, np.ones((15, 15), np.uint8))
    assert np.array_equal(got, expected)


@pytest.mark.skipif(not gpu_ops.gpu_available(), reason="no CUDA GPU / CuPy available")
def test_gpu_blur_matches_cpu(img):
    # The GPU blur (mode='mirror' + per-iteration rounding) must match cv2.blur exactly,
    # otherwise accumulated drift changes Otsu/skeleton decisions and detected counts.
    cpu = gpu_ops.iterated_box_blur(img, 19, 20, use_gpu=False)
    gpu = gpu_ops.iterated_box_blur(img, 19, 20, use_gpu=True)
    assert np.array_equal(cpu, gpu)
