# Parameter optimization in GRATEv2

GRATEv2 has ~13 pipeline thresholds (kernel sizes, blur iterations, FFT bandpass,
adjacency/clustering cutoffs, …). Tuning them by hand is tedious, so the project
optimizes them automatically against human-annotated ground truth, maximizing the
**mean IoU** of detected-crystal masks vs ground-truth masks on the training set.

`optimize.py` provides two optimizers behind one flag:

```bash
python optimize.py --optimizer cmaes --evals 200 --sigma0 0.25   # new: CMA-ES (gradient-free)
python optimize.py --optimizer gp    --calls 200 --initial 10    # original: Bayesian GP (skopt)
```

Both optimize the **same** 13-D space (`bayesianOpt.param_space`, the single source of
truth) and the **same** objective (`evaluate_params`), so their results are directly
comparable through the benchmark harness in `tests/`.

## Why not gradient-based (JAX / Julia)?

The original request was "add a gradient-based optimizer." After mapping the pipeline,
**that is not directly possible** for GRATEv2, and it's worth being precise about why:

The objective `params → mean IoU` runs through

```
box blur ×N → histEq → Otsu threshold → cv2 morphology (integer kernels)
→ skeletonize (iterative thinning) → skan graph + degree test
→ connected-components labeling → KDTree 0/1 adjacency → ConvexHull
→ alpha-shape (Delaunay) → argmax FFT peak → BINARY IoU
```

Almost every stage is a **non-differentiable discrete operation** (hard thresholds,
integer morphology, combinatorial graph clustering, `argmax`), and the final binary IoU
has **zero gradient** almost everywhere. There is no autodiff-traceable path from the
parameters to the score — and this is a property of the *algorithm*, not the language,
so neither **JAX** nor **Julia** can backpropagate through it as written.

| Param group | Differentiable? |
|---|---|
| `blur_iteration`, `Blur_kernel_propCons` | with relaxation (continuous-σ Gaussian) |
| `dspace_bandpass` | with relaxation (soft annular FFT window) |
| `closing/opening_k_size`, `cluster_size`, `pixThresh`, `ellipse_*`, `thresh_*`, `powSpec_peak_thresh`, `thresh_area_factor`, `alpha_shape_factor` | **no** (hard thresholds / integer / combinatorial) |

Only ~5 of 13 parameters are even *relaxable*.

## The plan: CMA-ES now, JAX soft-relaxation as research

**Step 1 — CMA-ES (this change).** Covariance Matrix Adaptation Evolution Strategy
(`pycma`) is a strong gradient-free optimizer for exactly this regime: noisy,
non-convex, mixed integer/continuous, box-constrained. Versus the existing GP:

- handles the 13-D mixed space without a surrogate model that struggles past ~10–15 dims;
- is **population-based**, so each generation is embarrassingly parallel — this composes
  directly with the multi-GPU work (Track 3): one candidate (or image-batch) per GPU;
- is robust to the noisy, multi-modal IoU landscape.

CMA-ES optimizes in a normalized `[0,1]^13` cube (all dims comparably scaled, which it
strongly prefers); integer dims are rounded at evaluation time.

**Step 2 — JAX differentiable "soft" front-half (planned, research branch).** Reimplement
only the *relaxable* front-half (Gaussian conv, sigmoid soft-threshold, log-sum-exp
soft-morphology, soft FFT ring) in JAX to expose true gradients for the ~5 relaxable
parameters, leaving skeletonize/graph/alpha-shape in the gradient-free outer loop
(a hybrid). This is gated on first **proving the relaxed objective tracks the real binary
IoU** on the benchmark set; until then it stays experimental.

**Why JAX over Julia** for step 2: the relaxable ops map cleanly onto
`jax.numpy`/`jax.scipy.signal` with `jit`/`grad`/`vmap`, run on the same NOVA GPUs as
Track 3, and interop with cupy/torch — while reusing the existing Python/OpenCV/skimage
code for the non-differentiable majority. Julia would force a full-language rewrite with
no out-of-the-box `skan`/`alphashape`/`regionprops` and a second HPC toolchain, for no
gain on the parts that actually dominate.

## Comparing against the baseline

Run a full optimization, then score the best params on the validation set with the
harness:

```bash
python optimize.py --optimizer cmaes --evals 200          # writes best_params_cmaes.cfg
# point a validation config at the tuned params, run it, then:
python tests/benchmark_baseline.py --config <tuned>.cfg --label cmaes_val \
    --gt Example/validation/groundTruth/Masks --run
```

The locked GP/manual baseline is mean IoU **0.585** on the 6 validation images
(see `tests/baseline/`). CMA-ES should match or beat it; because each eval runs the
pipeline over the 13 training images, a 200-eval run is on the order of hours on CPU
(and is the natural first consumer of the Track-3 multi-GPU parallelism).
