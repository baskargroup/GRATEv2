"""
GRATEv2 — baseline benchmark / regression harness.

Locks the behavior of the *current* implementation on the bundled ``Example/`` data
so that feature-track changes (cleanup, gradient-opt, CUDA/multi-GPU) can be proven
non-regressive against a committed golden baseline.

What it measures, written to ``tests/baseline/<label>/``:
  - ``counts.json``   per-image + total detected-crystal counts (cheapest regression signal)
  - ``numeric.json``  aggregate stats of per-crystal features (d-spacing, area, axes, angles)
  - ``iou.json``      per-image + mean IoU of detected masks vs ground-truth masks
                      (uses the SAME mask-gen + IoU as bayesianOpt.py, for parity)
  - ``timings.json``  wall-clock for the pipeline run
  - ``meta.json``     config snapshot, image set, python/lib versions, git commit

Usage (from the repo root, in the `gratev2` env):
  python tests/benchmark_baseline.py --config BO_200Evals.cfg --label baseline_val \\
      --gt Example/validation/groundTruth/Masks --run

  # score an already-produced latest version_N (skip re-running the pipeline):
  python tests/benchmark_baseline.py --config BO_200Evals.cfg --label baseline_val \\
      --gt Example/validation/groundTruth/Masks

The harness is intentionally self-contained except for importing the project's own
``genMaskFromAnnotationFile`` / ``compute_iou`` so the IoU number matches what the
optimizer actually optimizes.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import libconf  # noqa: E402

# Reuse the project's own mask-generation + IoU so the score matches the optimizer.
from bayesianOpt import generateMasks, compute_iou  # noqa: E402

# Per-crystal feature columns (the CORRECT 9-column schema from the per-image CSVs;
# the overall_dspace_*.csv is garbled by the missing-comma bug #3 and is NOT used).
FEATURE_COLUMNS = [
    "Crystal Area (nm^2)",
    "Crystal Angle (zero at X-axis and clockwise positive)",
    "D-Spacing(FFT, nm)",
    "crystalMajorAxis_length (nm)",
    "crystalMinorAxis_length (nm)",
    "MajorAxisAngle",
    "angleDifference",
]


def load_config(config_name: str) -> dict:
    cfg_path = REPO_ROOT / "configFiles" / config_name
    with cfg_path.open() as f:
        return dict(libconf.load(f))


def latest_version_dir(base_result_dir: Path) -> Path:
    versions = sorted(
        (p for p in base_result_dir.glob("version_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not versions:
        raise FileNotFoundError(f"No version_* dir found under {base_result_dir}")
    return versions[-1]


def run_pipeline(config_name: str) -> float:
    """Run main.py on the config; return wall-clock seconds."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "main.py", config_name],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"main.py {config_name} failed (exit {proc.returncode})")
    return dt


def read_per_image_csvs(version_dir: Path) -> dict[str, pd.DataFrame]:
    csv_dir = version_dir / "CSV"
    out = {}
    for csv_path in sorted(csv_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        out[csv_path.stem] = df
    return out


def compute_counts(per_image: dict[str, pd.DataFrame]) -> dict:
    per = {name: int(len(df)) for name, df in per_image.items()}
    return {
        "per_image": per,
        "total": int(sum(per.values())),
        "n_images": len(per),
    }


def _round(x, nd=6):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return None
    return round(float(x), nd)


def compute_numeric(per_image: dict[str, pd.DataFrame]) -> dict:
    """Aggregate per-crystal feature stats across all images (order-independent)."""
    frames = [df for df in per_image.values() if len(df)]
    if not frames:
        return {"n_crystals": 0, "features": {}}
    allrows = pd.concat(frames, ignore_index=True)
    features = {}
    for col in FEATURE_COLUMNS:
        if col not in allrows.columns:
            continue
        vals = pd.to_numeric(allrows[col], errors="coerce").dropna().to_numpy()
        if vals.size == 0:
            features[col] = {"n": 0}
            continue
        features[col] = {
            "n": int(vals.size),
            "mean": _round(np.mean(vals)),
            "median": _round(np.median(vals)),
            "std": _round(np.std(vals)),
            "min": _round(np.min(vals)),
            "max": _round(np.max(vals)),
            "sum": _round(np.sum(vals)),
        }
    return {"n_crystals": int(len(allrows)), "features": features}


def compute_iou_block(version_dir: Path, gt_masks_dir: Path) -> dict:
    """Generate detected masks from the run overlays, score IoU vs GT masks.

    Uses the project's own generateMasks/compute_iou (parity with bayesianOpt).
    """
    detected_masks_dir = version_dir / "Masks_detected"
    generateMasks(version_dir / "Images", detected_masks_dir, threshold_value=10)
    iou_list = compute_iou(detected_masks_dir, gt_masks_dir, get_iou_list=True)
    iou_list = {k: _round(v) for k, v in iou_list.items()}
    mean_iou = _round(np.mean(list(iou_list.values()))) if iou_list else None
    try:
        gt_rel = str(gt_masks_dir.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        gt_rel = str(gt_masks_dir)
    return {"per_image": iou_list, "mean": mean_iou, "gt_dir": gt_rel}


def collect_metrics(config_name: str, gt_rel: str, do_run: bool = False) -> dict:
    """Run (optionally) and score the latest version_N for a config. Reusable by tests."""
    cfg = load_config(config_name)
    base_result_dir = REPO_ROOT / str(cfg["base_result_dir"])
    timing = {}
    if do_run:
        timing["pipeline_wall_seconds"] = _round(run_pipeline(config_name), 3)
    version_dir = latest_version_dir(base_result_dir)
    per_image = read_per_image_csvs(version_dir)
    return {
        "config": cfg,
        "version_dir": version_dir,
        "counts": compute_counts(per_image),
        "numeric": compute_numeric(per_image),
        "iou": compute_iou_block(version_dir, REPO_ROOT / gt_rel),
        "timings": timing,
        "images": sorted(per_image.keys()),
    }


def env_versions() -> dict:
    mods = ["numpy", "scipy", "cv2", "skimage", "sklearn", "skopt", "pandas",
            "matplotlib", "skan", "shapely", "alphashape"]
    out = {"python": sys.version.split()[0]}
    for m in mods:
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                           capture_output=True, text=True)
        return r.stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="GRATEv2 baseline benchmark harness")
    ap.add_argument("--config", required=True, help="cfg name under configFiles/")
    ap.add_argument("--label", required=True, help="baseline label / subdir name")
    ap.add_argument("--gt", required=True, help="ground-truth Masks dir (repo-relative)")
    ap.add_argument("--run", action="store_true", help="run main.py before scoring")
    ap.add_argument("--outdir", default=None, help="override output dir")
    args = ap.parse_args()

    if args.run:
        print(f"Running pipeline: main.py {args.config} ...")
    m = collect_metrics(args.config, args.gt, do_run=args.run)
    cfg, version_dir = m["config"], m["version_dir"]
    counts, numeric, iou, timing = m["counts"], m["numeric"], m["iou"], m["timings"]
    print(f"Scoring run: {version_dir}")

    meta = {
        "config": args.config,
        "config_values": {k: v for k, v in cfg.items() if k != "post_processing"},
        "version_dir": str(version_dir.relative_to(REPO_ROOT)),
        "images": m["images"],
        "env": env_versions(),
        "git_commit": git_commit(),
    }

    outdir = Path(args.outdir) if args.outdir else (REPO_ROOT / "tests" / "baseline" / args.label)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, obj in [("counts", counts), ("numeric", numeric), ("iou", iou),
                      ("timings", timing), ("meta", meta)]:
        (outdir / f"{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True))

    print("\n=== BASELINE SUMMARY ===")
    print(f"images           : {counts['n_images']}")
    print(f"total crystals   : {counts['total']}  (per-image: {counts['per_image']})")
    print(f"mean IoU         : {iou['mean']}")
    print(f"per-image IoU    : {iou['per_image']}")
    if timing:
        print(f"pipeline wall    : {timing['pipeline_wall_seconds']} s")
    print(f"artifacts        : {outdir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
