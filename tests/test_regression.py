"""
Regression tests: assert the pipeline still reproduces the locked golden baseline
(tests/baseline/baseline_val/) on the bundled Example/ validation data.

These are the gate for every feature-track change. Run:

    conda activate gratev2
    pytest tests/test_regression.py -v

The module-scoped `metrics` fixture re-runs the pipeline once (~25 s, deterministic)
and the individual tests do fast comparisons. Set GRATEV2_SKIP_RUN=1 to score the
latest existing version_N instead of re-running (faster local iteration).

Tolerances:
  - crystal counts        : exact match (cheapest, sharpest regression signal)
  - mean / per-image IoU  : abs 1e-4 (deterministic detection -> should be exact)
  - numeric feature stats : rel 1e-3 / abs 1e-3 (refactor tolerance)
GPU numeric-parity ports may loosen tolerances via GRATEV2_TOL_REL / GRATEV2_TOL_ABS.
"""
import json
import os
from pathlib import Path

import pytest

from benchmark_baseline import collect_metrics, REPO_ROOT

GOLDEN_DIR = REPO_ROOT / "tests" / "baseline" / "baseline_val"
CONFIG = "BO_200Evals.cfg"
GT = "Example/validation/groundTruth/Masks"

TOL_REL = float(os.environ.get("GRATEV2_TOL_REL", "1e-3"))
TOL_ABS = float(os.environ.get("GRATEV2_TOL_ABS", "1e-3"))


def _golden(name):
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text())


pytestmark = pytest.mark.skipif(
    not GOLDEN_DIR.exists(),
    reason=f"golden baseline not found at {GOLDEN_DIR}; run benchmark_baseline.py --run first",
)


@pytest.fixture(scope="module")
def metrics():
    do_run = os.environ.get("GRATEV2_SKIP_RUN", "0") != "1"
    return collect_metrics(CONFIG, GT, do_run=do_run)


def test_crystal_counts_exact(metrics):
    golden = _golden("counts")
    assert metrics["counts"]["per_image"] == golden["per_image"]
    assert metrics["counts"]["total"] == golden["total"]
    assert metrics["counts"]["n_images"] == golden["n_images"]


def test_mean_iou(metrics):
    golden = _golden("iou")
    assert metrics["iou"]["mean"] == pytest.approx(golden["mean"], abs=1e-4)


def test_per_image_iou(metrics):
    golden = _golden("iou")["per_image"]
    got = metrics["iou"]["per_image"]
    assert set(got) == set(golden)
    for name, gv in golden.items():
        assert got[name] == pytest.approx(gv, abs=1e-4), name


def test_numeric_features(metrics):
    golden = _golden("numeric")
    assert metrics["numeric"]["n_crystals"] == golden["n_crystals"]
    gfeat = golden["features"]
    got = metrics["numeric"]["features"]
    for col, gstats in gfeat.items():
        if "mean" not in gstats:
            continue
        assert col in got, f"missing feature column {col}"
        assert got[col]["n"] == gstats["n"], f"{col} count changed"
        for stat in ("mean", "median", "std", "min", "max"):
            assert got[col][stat] == pytest.approx(
                gstats[stat], rel=TOL_REL, abs=TOL_ABS
            ), f"{col}.{stat}"
