"""
Fast unit tests for the optimizer mechanics in optimize.py, using a synthetic
objective (no pipeline runs). Verifies bounds mapping, integer rounding, and that
CMA-ES actually improves the objective. A separate, slow integration smoke
(`test_cmaes_real_pipeline`) is marked and skipped by default.
"""
import numpy as np
import pytest

import optimize as opt


def test_bounds_and_integer_mask_matches_space():
    lows, highs, is_int = opt.bounds_and_integer_mask()
    assert len(lows) == len(opt.PARAM_NAMES) == 13
    assert (highs > lows).all()
    # The four known integer dims in the GRATEv2 search space:
    int_names = {opt.PARAM_NAMES[i] for i in range(len(is_int)) if is_int[i]}
    assert int_names == {"blur_iteration", "closing_k_size", "opening_k_size", "cluster_size"}


def test_vector_to_params_maps_bounds_and_rounds_integers():
    lows, highs, is_int = opt.bounds_and_integer_mask()
    at_low = opt.vector_to_params(np.zeros(13), lows, highs, is_int)
    at_high = opt.vector_to_params(np.ones(13), lows, highs, is_int)
    for i, name in enumerate(opt.PARAM_NAMES):
        assert at_low[name] == pytest.approx(int(round(lows[i])) if is_int[i] else lows[i])
        assert at_high[name] == pytest.approx(int(round(highs[i])) if is_int[i] else highs[i])
        if is_int[i]:
            assert isinstance(at_low[name], int) and isinstance(at_high[name], int)


def _synthetic_evaluator():
    """A smooth synthetic 'IoU' peaked at a fixed target in normalized space."""
    lows, highs, is_int = opt.bounds_and_integer_mask()
    span = highs - lows
    target_unit = np.full(13, 0.7)

    def evaluate(params: dict) -> float:
        x = np.array([params[n] for n in opt.PARAM_NAMES], dtype=float)
        x_unit = (x - lows) / span
        # smooth quadratic bowl peaked at the target (CMA-ES converges cleanly on this)
        mse = np.mean((x_unit - target_unit) ** 2)
        return float(1.0 - mse)  # in (.., 1], maximized at the target

    return evaluate, target_unit


def test_cmaes_optimizes_synthetic_objective():
    evaluate, _ = _synthetic_evaluator()
    best_params, best_iou, history = opt.run_cmaes(
        n_evals=200, sigma0=0.3, seed=1, evaluate=evaluate)

    # mechanics
    assert 0 < len(history) <= 200 + 16  # may overshoot by up to one population
    lows, highs, _is_int = opt.bounds_and_integer_mask()
    for i, name in enumerate(opt.PARAM_NAMES):
        assert lows[i] - 1 <= best_params[name] <= highs[i] + 1

    # it must clearly beat the center-of-cube starting point (center IoU = 0.96 here)
    center = opt.vector_to_params(np.full(13, 0.5), *opt.bounds_and_integer_mask())
    assert best_iou > evaluate(center)
    assert best_iou > 0.99  # converges near the peak (1.0; integer dims leave a tiny residual)


@pytest.mark.skipif(
    True, reason="slow: runs the real pipeline on the 13 training images per eval; "
                 "run manually with: python optimize.py --optimizer cmaes --evals 2")
def test_cmaes_real_pipeline():
    best_params, best_iou, history = opt.run_cmaes(n_evals=2, sigma0=0.25, seed=42)
    assert 0.0 <= best_iou <= 1.0
    assert len(history) >= 1
