# GRATEv2 tests & benchmark harness

These lock the **current implementation's** behavior on the bundled `Example/` data,
so the three feature tracks (cleanup/packaging, gradient-opt, CUDA/multi-GPU) can be
proven non-regressive against a committed golden baseline.

## Environment

```powershell
conda env create -f ../environment-baseline.yml   # creates `gratev2` (Python 3.8 + pinned 2021 stack)
conda activate gratev2
```

## Lock / refresh the golden baseline

```powershell
python tests/benchmark_baseline.py --config BO_200Evals.cfg --label baseline_val ^
    --gt Example/validation/groundTruth/Masks --run
```

Writes `tests/baseline/baseline_val/{counts,numeric,iou,timings,meta}.json`.
Re-run only when you intend to move the baseline (and explain why in the commit).

## Run the regression gate

```powershell
pytest tests/test_regression.py -v
# faster local loop (score the latest existing run instead of re-running the pipeline):
$env:GRATEV2_SKIP_RUN = "1"; pytest tests/test_regression.py -v
```

## Locked baseline (BO_200Evals.cfg on Example/validation, 6 images)

| Metric | Value |
|--------|-------|
| total crystals | **13** (per-image 2,2,1,4,3,1) |
| mean IoU vs GT masks | **0.585** |
| pipeline wall-clock | ~25 s (6 imgs, ProcessPool) |
| detection determinism | per-image CSVs byte-identical across runs ✅ |

## Tolerances (regression gate)

- crystal counts — **exact** (sharpest signal; any silent detection change fails)
- mean / per-image IoU — abs `1e-4` (detection is deterministic → effectively exact)
- numeric feature stats — rel/abs `1e-3` (refactor tolerance)

GPU numeric-parity ports may loosen via `GRATEV2_TOL_REL` / `GRATEV2_TOL_ABS` env vars.

## Notes

- IoU uses the project's own `genMaskFromAnnotationFile` + `compute_iou` (from
  `bayesianOpt.py`) so the number matches what the optimizer optimizes.
- Numeric stats come from the **per-image** `CSV/*.csv` (correct 9-column schema);
  the `overall_dspace_*.csv` is garbled by bug #3 (missing comma, `main.py:178`) and
  is deliberately not used.
- `_env_smoke.py` is a throwaway import check (git-ignored).
