"""
Unified parameter optimizer for GRATEv2 (gradient-free).

Adds **CMA-ES** (Covariance Matrix Adaptation Evolution Strategy, via `pycma`)
alongside the original scikit-optimize **Bayesian GP** search, behind a single
``--optimizer {gp,cmaes}`` flag. Both optimize the *same* 13-parameter space and the
*same* objective (mean IoU of detected masks vs ground truth on the training set),
so results are directly comparable against the locked baseline harness.

Why CMA-ES (not autodiff): the GRATEv2 objective runs through Otsu thresholding,
OpenCV morphology, skeletonization, graph connected-components and a binary-IoU
score — it is non-differentiable end to end, so gradient methods (JAX/Julia) cannot
backprop through it. CMA-ES is a strong gradient-free optimizer for exactly this
kind of noisy, mixed integer/continuous, box-constrained, non-convex landscape, and
it is population-based (each generation is embarrassingly parallel — see Track 3).

A differentiable JAX "soft" relaxation of the front-half ops is planned as a separate
research step (see CLAUDE.md §10A); this module is the pragmatic first win.

Usage (from repo root, in the `gratev2` env; `pip install cma`):
    python optimize.py --optimizer cmaes --evals 200 --sigma0 0.25 --seed 42
    python optimize.py --optimizer gp    --calls 200 --initial 10

Both write best params + a convergence log to ``Example/training/evaluations/``.
The objective is slow (each eval runs the pipeline over the 13 training images), so
for a quick mechanics check use ``--evals 2``.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import bayesianOpt as bo  # reuse the project's config/run/mask/IoU machinery

# The 13-D search space, taken verbatim from bayesianOpt.param_space (single source of truth).
PARAM_NAMES = [d.name for d in bo.param_space]


def bounds_and_integer_mask():
    """Return (lows, highs, is_integer) arrays derived from bo.param_space."""
    lows, highs, is_int = [], [], []
    for d in bo.param_space:
        lows.append(float(d.low))
        highs.append(float(d.high))
        is_int.append(type(d).__name__ == "Integer")
    return np.asarray(lows), np.asarray(highs), np.asarray(is_int)


def evaluate_params(params: dict) -> float:
    """Run the pipeline on the TRAINING set with `params`; return mean IoU vs GT masks.

    Mirrors bayesianOpt.objective but (a) returns +IoU (caller negates for minimizers)
    and (b) cleans the run dir with shutil.rmtree — cross-platform, fixing the Unix-only
    `os.system('rm -rf ...')` (bug #5) so the optimizer works on Windows too.
    """
    prj = bo.pths["prj_fpth"]
    bo.createConfigFile(prj / bo.pths["cfg_rpth"], dict(params), trainingRun=True)
    bo.run_algorithm()  # subprocess: python main.py BO.cfg

    trn_eval = prj / bo.pths["trn_rpth"] / bo.trn_subD["eval"]
    trn_gt = prj / bo.pths["trn_rpth"] / bo.trn_subD["gt"]
    idx = bo.updateTemplateIndex(trn_eval, bo.pths["run_tmplt"], 0)
    run_dir = trn_eval / bo.pths["run_tmplt"].format(idx)

    bo.generateMasks(run_dir / bo.run_subD["img"], run_dir / bo.run_subD["mask"],
                     threshold_value=10)
    score = bo.compute_iou(run_dir / bo.run_subD["mask"], trn_gt / bo.run_subD["mask"])
    shutil.rmtree(run_dir, ignore_errors=True)
    return float(score)


def vector_to_params(x_unit, lows, highs, is_int) -> dict:
    """Map a unit-cube vector x in [0,1]^13 to a named, bounds-respecting param dict.

    CMA-ES optimizes in a normalized [0,1] space (all dims comparably scaled, which
    CMA-ES strongly prefers); integer dims are rounded at evaluation time.
    """
    real = lows + np.clip(np.asarray(x_unit), 0.0, 1.0) * (highs - lows)
    out = {}
    for i, name in enumerate(PARAM_NAMES):
        out[name] = int(round(real[i])) if is_int[i] else float(real[i])
    return out


def run_cmaes(n_evals=200, sigma0=0.25, seed=42, popsize=None, evaluate=evaluate_params,
              on_eval=None):
    """CMA-ES over the normalized [0,1]^13 cube. Returns (best_params, best_iou, history).

    `evaluate` is injectable so the optimizer mechanics can be unit-tested with a fast
    synthetic objective (no pipeline runs). `on_eval(n, params, iou)` is an optional hook.
    """
    import cma

    lows, highs, is_int = bounds_and_integer_mask()
    opts = {"bounds": [0.0, 1.0], "seed": seed, "maxfevals": n_evals, "verbose": -9}
    if popsize:
        opts["popsize"] = popsize
    es = cma.CMAEvolutionStrategy([0.5] * len(PARAM_NAMES), sigma0, opts)

    best_params, best_iou = None, -1.0
    history = []
    while not es.stop() and es.countevals < n_evals:
        solutions = es.ask()
        losses = []
        for x in solutions:
            params = vector_to_params(x, lows, highs, is_int)
            iou = evaluate(params)
            losses.append(-iou)  # CMA-ES minimizes
            history.append({"eval": len(history) + 1, "iou": iou, **params})
            if iou > best_iou:
                best_iou, best_params = iou, params
            if on_eval:
                on_eval(len(history), params, iou)
        es.tell(solutions, losses)
    return best_params, best_iou, history


def run_gp(n_calls=200, n_initial=10, seed=42, evaluate=evaluate_params, on_eval=None):
    """Bayesian GP (skopt) over the same space + objective (uses the bug-fixed evaluate)."""
    from skopt import gp_minimize
    from skopt.utils import use_named_args

    state = {"n": 0, "best_params": None, "best_iou": -1.0, "history": []}

    @use_named_args(bo.param_space)
    def objective(**params):
        iou = evaluate(dict(params))
        state["n"] += 1
        state["history"].append({"eval": state["n"], "iou": iou, **params})
        if iou > state["best_iou"]:
            state["best_iou"], state["best_params"] = iou, dict(params)
        if on_eval:
            on_eval(state["n"], dict(params), iou)
        return -iou

    gp_minimize(objective, bo.param_space, acq_func="EI", n_calls=n_calls,
                n_initial_points=n_initial, random_state=seed)
    return state["best_params"], state["best_iou"], state["history"]


def write_results(out_dir: Path, optimizer: str, best_params: dict, best_iou: float,
                  history: list):
    out_dir.mkdir(parents=True, exist_ok=True)
    bo.createConfigFile(out_dir / f"best_params_{optimizer}.cfg", dict(best_params),
                        trainingRun=True)
    hist_path = out_dir / f"history_{optimizer}.csv"
    if history:
        with hist_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    (out_dir / f"best_{optimizer}.txt").write_text(
        f"optimizer: {optimizer}\nbest mean IoU (train): {best_iou}\n"
        + "\n".join(f"{k}: {v}" for k, v in best_params.items())
    )
    print(f"\nBest mean IoU (train): {best_iou:.6f}")
    print(f"Best params: {best_params}")
    print(f"Artifacts: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="GRATEv2 parameter optimizer (gp | cmaes)")
    ap.add_argument("--optimizer", choices=["gp", "cmaes"], default="cmaes")
    ap.add_argument("--evals", type=int, default=200, help="cmaes: max objective evals")
    ap.add_argument("--sigma0", type=float, default=0.25, help="cmaes: initial step (unit cube)")
    ap.add_argument("--popsize", type=int, default=None, help="cmaes: population size")
    ap.add_argument("--calls", type=int, default=200, help="gp: n_calls")
    ap.add_argument("--initial", type=int, default=10, help="gp: n_initial_points")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    trn_eval = bo.pths["prj_fpth"] / bo.pths["trn_rpth"] / bo.trn_subD["eval"]

    # Prepare training ground-truth masks once, then sanity-check the data layout.
    bo.generateMasks_inTrn_GT(bo.pths["prj_fpth"] / bo.pths["trn_rpth"])
    bo.checkDirStructure()

    def log(n, params, iou):
        print(f"[{args.optimizer}] eval {n}: IoU={iou:.4f}")

    t0 = time.perf_counter()
    if args.optimizer == "cmaes":
        best_params, best_iou, history = run_cmaes(
            n_evals=args.evals, sigma0=args.sigma0, popsize=args.popsize,
            seed=args.seed, on_eval=log)
    else:
        best_params, best_iou, history = run_gp(
            n_calls=args.calls, n_initial=args.initial, seed=args.seed, on_eval=log)
    dt = time.perf_counter() - t0

    write_results(trn_eval, args.optimizer, best_params, best_iou, history)
    print(f"Optimization wall-clock: {dt:.1f} s over {len(history)} evals")


if __name__ == "__main__":
    main()
