# CLAUDE.md — GRATEv2

> HRTEM lattice-fringe crystal-detection pipeline + Bayesian-optimization tuning.
> Repo root: `C:\Users\dgamdha\work\Projects\GRATE\project\code` (origin: `baskargroup/GRATEv2`, branch `master`).
> Paper: arXiv:2411.03474 (GRATEv2).

This file is the authoritative working doc for the codebase. It is kept up to date as work proceeds.

---

## 0. Current working state (this session)

**Goal (user request):** professionalize + speed up GRATEv2 along three tracks, each on its own branch with a PR, every change benchmarked against a locked baseline of the *current* implementation on the bundled `Example/` data.

| Phase | Status | Notes |
|-------|--------|-------|
| 1. Deep analysis + this CLAUDE.md | ✅ done | 10-agent analysis workflow; findings below. |
| 2. Reproducible env + baseline run | 🟡 in progress | Faithful baseline env **built & verified**: conda env `gratev2` (Python 3.8 + pinned 2021 subset). Baseline run next. |
| 3. Benchmark + regression test harness | ⬜ pending | Locks runtime / IoU / crystal-count / numeric baselines on `Example/`. |
| Track 1 — cleanup, bugfix, packaging, CLI/UI | ⬜ pending | branch `feat/cleanup-packaging`. |
| Track 2 — gradient-based optimization | ⬜ pending | branch `feat/gradient-opt`. See §10A — naive autodiff is **not** viable; plan = CMA-ES first, JAX soft-relaxation as research. |
| Track 3 — native CUDA + multi-GPU (NOVA) | ⬜ pending | branch `feat/cuda-multigpu`. See §10B — image-level dask-SLURM first, cuCIM front-half second. |

**Baseline env (verified working):**
```powershell
# already created this session; recreate with:
conda create -n gratev2 python=3.8 -y
conda activate gratev2
pip install numpy==1.20.3 scipy==1.7.1 opencv-python==3.4.16.57 scikit-image==0.18.3 \
  scikit-learn==1.0.1 scikit-optimize==0.10.2 pandas==1.3.4 matplotlib==3.4.3 \
  libconf==2.0.1 skan==0.9 numba==0.54.1 llvmlite==0.37.0 Shapely==1.8.2 \
  alphashape==1.3.1 trimesh==3.9.34 descartes==1.1.0 seaborn==0.13.2 Pillow==8.4.0 \
  networkx==2.6.3 imagecodecs==2023.3.16 tifffile==2021.10.12
```
`trimesh` **must** be pinned to `3.9.34`: trimesh ≥4 imports `numpy.typing.NDArray` (needs numpy ≥1.21) and breaks `alphashape` under numpy 1.20.3. This env reproduces the original 2021 stack faithfully (cv2 3.4.16 → the OpenCV-3 `findContours` signature works; `np.bool` still present; `skan 0.9`'s 3-return `skeleton_to_csgraph` API). The unused geo stack (geopandas/rasterio/fiona/earthpy/plotnine/dask/plantcv from `requirements.txt`) is intentionally omitted.

---

## 1. Project overview

GRATEv2 detects and measures **crystalline domains in high-resolution TEM (HRTEM) micrographs** of conjugated polymers. Given a single grayscale micrograph (the included data are 4096×4096), it finds regions where lattice fringes are present, groups collinear fringes into candidate crystals, and reports per-crystal **size, orientation, d-spacing, and area** to a CSV plus an annotated overlay image.

In plain terms, per image:

1. Blur + equalize + Otsu-threshold to isolate bright lattice fringes.
2. Skeletonize the fringe pattern to 1-px centerlines ("backbones").
3. Break backbones at junctions, chop them into fixed-length segments, fit one **ellipse** per segment.
4. Connect nearby, similarly-oriented ellipses into a graph; **connected components = candidate crystals**.
5. Per cluster: convex hull, a **bandpass-FFT d-spacing** measurement on the *original* image, an **alpha-shape** (shrink-wrap) area, and PCA-based size/orientation.
6. Write per-image CSV + annotated PNG.

A separate **Bayesian-optimization** driver (`bayesianOpt.py`) tunes the ~13 pipeline thresholds by running the whole pipeline as a subprocess and scoring its output masks against human-annotated ground truth via **mean IoU**.

---

## 2. Architecture & data flow

```
CLI: python main.py <cfg_name> [dspace_nm]
        │
main.py  load_config (main.py:19) ─ parse configFiles/<cfg> via libconf
        │  prepare_parameters (main.py:44) ─ build flat `parameters` dict, nm→pixel conversions
        │  process_image (main.py:169) ─ ProcessPoolExecutor over images in data_dir
        ▼
grate.py  ImageProcessor.GRATE (grate.py:36) ── orchestrator, @timeit, per-image
        │     calls stages 0→12 in sequence (see below)
        ▼
ops.py    process_cluster (ops.py:104) ─ per-cluster features
          evaluateDspacing (ops.py:263) ─ FFT bandpass d-spacing (hot path)
utils.py  geometry/IO: getAlphaShape, getCrystalSizeAndOrientation, minDist, versioned dirs

bayesianOpt.py  gp_minimize objective (bayesianOpt.py:311):
        writes BO.cfg → subprocess `python main.py BO.cfg` → generateMasks → compute_iou vs GT → return -IoU
```

### Pipeline stages (per image, all in `grate.py` unless noted)

| # | Stage | Entry | Key libs |
|---|-------|-------|----------|
| 0 | Load + cache RGB copy | `__init__` :29, `save_image_to_result_dir` :84 | cv2 |
| 1 | Blur ×N + histEq + Otsu | `BlurThresh` :95 | cv2 |
| 2 | Morphology (close/open, conditional on `d space pix`≥78) | `process_skeleton` :116, `Closing` :464, `Opening` :477 | cv2 |
| 3 | Skeletonize | `Skeletonize` :489 | skimage |
| 4 | Break backbones at junctions (degree>2) | `BreakBranches` :126 | skan |
| 5 | Label backbone fragments | `SkeletonSegmentation` :140 | skimage |
| 6 | Length filter + uniform chopping | `Filtered_Uniform_BB` :151 | numpy |
| 7 | Ellipse fit per segment + aspect filter | `EllipseConstruction` :181 | skimage, pandas |
| 8 | Adjacency matrix (KDTree + minDist + angle) | `AdjacencyMat` :215 | sklearn, numpy |
| 9 | Graph clustering → crystals | `ConnecComp` :311 | scipy.sparse |
| 10a | Convex hull / bbox / centroid | `ops.process_cluster` :104 | scipy |
| 10b | **d-spacing via bandpass FFT** (on *original* image) | `ops.evaluateDspacing` :263 | numpy.fft |
| 10c | Alpha-shape area + area filter | `getAlphaShape` (utils) :192 | alphashape, shapely |
| 10d | PCA size/orientation features | `getCrystalSizeAndOrientation` (utils) :114 | sklearn |
| 11 | Plot overlays + save PNG | `PlottingAndSaving` :364 | matplotlib, cv2 |
| 12 | Aggregate + write CSV / bbox | `process_and_save_dataframe` :407 | pandas, pickle |

**Note:** stage 10b re-samples the *raw* (pre-blur) image for the FFT, so d-spacing is measured on real fringe intensities, not the binary.

---

## 3. Repository map

**CORE** — the pipeline + tuning loop:

| File | Role |
|------|------|
| `main.py` | CLI entry; config load, parameter assembly, per-image ProcessPool, CSV aggregation. |
| `grate.py` | `ImageProcessor.GRATE` orchestrator + all per-image stages. |
| `ops.py` | Per-cluster features, FFT/bandpass d-spacing, plotting helpers, GT-mask gen used by BO. |
| `utils.py` | Geometry (PCA, alpha-shape, minDist), versioned dirs, pixel-size converter, `timeit`. |
| `bayesianOpt.py` | skopt GP/EI driver; IoU objective via subprocess; checkpoint/resume; validation finalize. |
| `configFiles/*.cfg` | libconf parameter sets (see §4). |
| `requirements.txt` | Pinned 2021-era lockfile (stale; see §11). |
| `Example/` | Bundled train (13 .tif) + val (6 .png) dataset + GT (see §7). ~770 MB. |

**AUX** — standalone, run-by-hand, *not imported by the pipeline*:

| File | Role |
|------|------|
| `postProcessing.py` | Post-hoc CSV filtering + same-d-spacing pair metrics → feeds plotting. |
| `plotting.py` | Publication histograms/KDEs/Wasserstein data-sufficiency plots. |
| `statiticalAnalysis.py` | GMM 1- vs 2-component bimodality test on d-spacing (misspelled filename). |
| `vggAnnotatorCSVRead.py` | Draws green polygon *outlines* over inputs for GT QA (NOT a mask generator). |
| `helper/tif2png.py` | Batch .tif→.png CLI. |
| `helper/brightenTEM.py` | Batch brightness/contrast CLI (PIL). |
| `others/acrossDSpacingInfo.py` | Cross-d-spacing pair analysis. |
| `slidingWindow_fft_benchmark/sliding_window_fft.py` | Alternative sliding-window FFT detector for benchmarking. |

**DEAD / superseded:**

| Item | Role |
|------|------|
| `others/plotting_old.py` | Legacy of `plotting.py`; `str / str` path bug at :84, undefined `uniformDist` at :121. |
| `ops.py:40` `# @njit` | Commented-out numba decorator on `majorAxisPoints`; numba pinned but unused at runtime (pulled in by skan). |
| `backboneCoords` (`grate.py:323/336`) | Initialized `[]`, never populated; writes empty pickle when enabled. |

---

## 4. Configuration reference

Configs are **libconf** (C-style libconfig). `main.py` flattens them into a `parameters` dict; the `*_propCons` knobs are multiplied by `dspace_pix` (= `int(dspace_nm * pix_2_nm)`) to derive pixel sizes (`calculate_pixel_size`, utils.py, **truncates toward zero**).

| Config key | Meaning | manual.cfg default |
|------------|---------|--------------------|
| `blur_iteration` | # of box-blur passes (stage 1) | 15 |
| `Blur_kernel_propCons` | × dspace_pix → blur kernel (forced odd) | 0.15 |
| `closing_k_size` | morphology close kernel | 15 |
| `opening_k_size` | morphology open kernel | 17 |
| `pixThresh_propCons` | × dspace_pix → min backbone length | 0.625 |
| `ellipse_len_propCons` | × dspace_pix → segment chop length / KDTree radius | 1.5 |
| `ellipse_aspect_ratio` | min major/minor to keep ellipse | 5 |
| `thresh_dist_propCons` | × dspace_pix → adjacency max distance | 2 |
| `thresh_theta` | adjacency max orientation Δ (deg) | 10 |
| `cluster_size` | min ellipses per crystal cluster | 7 |
| `dspace_bandpass` | FFT ring half-width (frac of d-spacing) | 0.2 |
| `powSpec_peak_thresh` | FFT peak-vs-ring-mean factor | 1.15 |
| `thresh_area_factor` | min crystal area = factor·d_space² | 4 |
| `alpha_shape_factor` | shrink-wrap tightness | 0.005 |
| `dspace_nm` | target d-spacing list (nm); overridable by argv[2] | [1.9] |
| `pix_2_nm` | px per nm calibration | 78.5 |
| `data_dir` | input dir (joined to repo root, main.py:49) | DATA/… (often broken; see §5) |
| `base_result_dir` | output base for `version_N/` | Results/temp |
| `debug` | 1 = single image + save all stage images | 0 |
| `save_BB` | save bounding-box annotations (gates dir) | 0 |
| `save_backbone_coords` | save backbone pickle (gates dir; currently empty) | 0 |
| `result_display` | show final image in notebook (calls `plt.show()`) | 0 |
| `image_scale_percent` | display scaling | 50 |
| `bayesian_opt_run` | BO-sweep flag; changes figure layout | True |
| `post_processing.ds_lower_bound`/`ds_upper_bound` | d-spacing outlier band (nm) — **parsed but NOT read in main.py**; used by `postProcessing.py` | 1.1 / 3.2 |
| `post_processing.threshold_area_factor` | post-hoc area factor (distinct from top-level) | 7 |

**Config flavors:** `BO*.cfg` hold BO-tuned floats; `para.cfg`/`paraSC.cfg`/`manual.cfg` are hand-tuned, commented templates. **`BO_200Evals.cfg` is the only one wired to the shipped `Example/` data** (`data_dir='Example/validation/input'`).

---

## 5. How to run (baseline on `Example/`)

> Working dir = repo root. Activate the verified env: `conda activate gratev2` (see §0).

```powershell
conda activate gratev2
# the only config wired to shipped data out of the box:
python main.py BO_200Evals.cfg
```

### ⚠ Config-path mismatch (the #1 gotcha)

Most configs point at a **git-ignored, non-shipped `DATA/` tree**, not the bundled `Example/`:

- ✅ `BO_200Evals.cfg` → `data_dir='Example/validation/input'` — **works unchanged.**
- ❌ `BO.cfg`, `manual.cfg`, `para.cfg`, `BO_run3/run4`, `paraSC.cfg` → `DATA/...` → empty `image_files` or `FileNotFoundError`.

`para.cfg` is the `.vscode/launch.json` default, so the natural launch path is broken. To use one of the broken ones, edit `data_dir = "Example/validation/input"` and `base_result_dir = "Example/validation/output/..."`.

### ⚠ Windows-fatal bug (current code, fix before running on Windows)

`main.py:26` — `config_file_name = str(config_file_path).split('/')[-1]` never splits Windows backslash paths, so the saved-config filename becomes a full `C:\...` string and `open(version_result_dir / config_file_name, 'w')` (main.py:129) raises `OSError`. **Fix:** `config_file_name = config_file_path.name`. (Tracked as bug #2; lands in the prereq fix branch.)

**Expected output:** `Example/validation/output/BO_para/version_1/` with `Images/`, `CSV/`, `Masks/`, copied cfg, `color.txt`, and `overall_dspace_1.9.csv`.

---

## 6. Bayesian optimization (`bayesianOpt.py`)

- **Objective:** minimize `-IoU` where IoU = mean binary IoU (threshold 127, `np.logical_and/or`) of pipeline output masks vs GT masks (`compute_iou`, bayesianOpt.py:259). No Wasserstein, no batching — pure mean IoU. (README mentions Wasserstein thresholds; not implemented in this driver.)
- **Per eval:** write `configFiles/BO.cfg` → `subprocess.run(['python','main.py','BO.cfg'])` → newest `version_N/Images` → `generateMasks` → IoU vs `training/groundTruth/Masks` → `rm -rf` run dir → return `-score`.
- **Search space (13 params, all Real/Integer, no Categorical)** — bayesianOpt.py:20-34:
  `blur_iteration` [5,20]·int, `Blur_kernel_propCons` [0.1,0.5], `closing_k_size` [1,20]·int, `opening_k_size` [1,20]·int, `pixThresh_propCons` [0,1], `ellipse_len_propCons` [0.5,5], `ellipse_aspect_ratio` [2,7], `thresh_dist_propCons` [1,5], `thresh_theta` [5,15], `cluster_size` [1,10]·int, `dspace_bandpass` [0.1,0.5], `powSpec_peak_thresh` [1,1.5], `thresh_area_factor` [1,5].
- **gp_minimize:** `acq_func='EI'`, `n_calls=300`, `n_initial_points=10` (→0 when resuming), `random_state=42`.
- **Checkpointing:** atomic pickle (`robust_save_checkpoint`, temp-file + `os.replace`) to `Example/training/evaluations/checkpoint.pkl` every `store_frequency=30` and at the final eval; resume seeds `x0=x_iters, y0=func_vals`.
- **Paths:** `pths` (bayesianOpt.py:36-42) already hardcode `Example/training` + `Example/validation` — no edit needed. For a smoke test: set `n_calls=3, n_initial_points=2` and replace `os.system('rm -rf …')` (:340) with `shutil.rmtree(..., ignore_errors=True)` (Windows).

---

## 7. Included dataset & ground-truth use

All under `Example/` (~770 MB), HRTEM `FoilHole_*` micrographs of conjugated polymers, all **4096×4096**:

- **Training (13):** `input/*.tif` (8-bit grayscale, ~16 MB each), `groundTruth/Images/*.png` (RGBA overlays), `groundTruth/Masks/*.png` (8-bit binary), `evaluations/` (BO output target, placeholder only).
- **Validation (6):** `input/*.png` (**PNG, not TIF**), `groundTruth/Images/*.png`, `groundTruth/Masks/*.png`, `groundTruth/annotation.csv` (VGG Image Annotator export, polygon rows), `output/{BO_para,manual_para}/` (placeholder only).
- Train/val filenames are **disjoint** (no leakage). `ACCEPTED_FORMATS=['.tif','.tiff','.png']` so mixed formats are fine.

**Ground-truth → mask:** `genMaskFromAnnotationFile` (bayesianOpt.py:151) detects colored (non-grayscale) annotation outlines by thresholding `max(|R-G|,|R-B|,|G-B|)` at 10, fills contours → binary mask. `generateMasks_inTrn_GT` builds training masks once before optimization. Each pipeline run's overlays are mask-ified the same way, then `compute_iou` compares run masks vs GT masks at threshold 127. (`vggAnnotatorCSVRead.py` is a *separate* QA tool that only draws green outlines — it does **not** produce the binary masks BO consumes.)

---

## 8. Known bugs & smells (ranked, with file:line)

**HIGH**
1. `ops.py:326` — `np.zeros(..., dtype=np.bool)`. `np.bool` removed in NumPy ≥1.24 → `AttributeError` on every d-spacing call on a modern stack. Fix: `dtype=bool`. *(Works in baseline env: numpy 1.20.3.)*
2. `main.py:26` — POSIX-only `split('/')` breaks config-filename parsing on Windows → `OSError` at `main.py:129`. Fix: `config_file_path.name`.
3. `main.py:178` — **missing comma** between `'D-Spacing(FFT, nm)'` and `'crystalMajorAxis_length (nm)'` silently concatenates into one column; template `df_overall` has 8 cols not 9 → garbled overall-CSV header. Fix: add comma; define the column list once as a shared constant (also used at grate.py:432).
4. `bayesianOpt.py:185` — `_, contours, hierarchy = cv2.findContours(...)` is the OpenCV-3 signature; OpenCV 4.x returns 2 values → `ValueError`, breaks all mask generation on a modern stack. Fix: 2-value unpack or `[-2:]` idiom. *(Works in baseline env: cv2 3.4.16.)*
5. `bayesianOpt.py:340` — `os.system('rm -rf …')` is Unix-only, silently fails on Windows → stale `version_N` dirs → `updateTemplateIndex` scores the wrong run. Fix: `shutil.rmtree`.
6. `requirements.txt:84` — `sklearn==0.0` dummy package errors on install since Dec 2023. Remove it.

**MEDIUM**
7. `main.py:135-143` — `run_image_processor` swallows all exceptions, returns empty DataFrame → per-image failures silently drop images; partial runs look successful. Log traceback + surface failures.
8. `bayesianOpt.py:444-455` — `robust_save_checkpoint` references `temp_name` in `except` before assignment → `NameError` masks the real error on early failure. Init `temp_name=None`.
9. `utils.py` `pick_unique_colors` — unseeded `random.sample` (non-reproducible overlay colors → **breaks determinism**) and asserts `count<=5` (>5 d-spacings aborts). Seed + use a colormap. **Must fix before locking a byte-identical baseline.**
10. `grate.py:168` — `(ind+1) % parameters['ellipse pixel size']`; truncation can make `ellipse pixel size`==0 → `ZeroDivisionError` (then swallowed by #7). Guard `max(1, int(...))`.
11. `grate.py:215-268` — `AdjacencyMat` builds a dense N×N matrix then immediately converts to sparse (O(N²) waste); redundant `np.maximum(A_Mat,A_Mat.T)` at :245.
12. `bayesianOpt.py:264/246` — `file_path.suffix in '.png'` is a substring test, not equality. Use `== '.png'`.

**LOW**
13. `ops.py:40` / numba — pinned (via skan) but only a commented-out `# @njit`; either drop the optimization intent or re-enable on the hot `majorAxisPoints`.
14. `utils.py` `timeit` only prints for names `process_images`/`process_images_serial`/`main`; per-stage `@timeit` in `grate.py` print nothing (and the real fn is `process_image`). Flip the filter to expose per-stage costs (needed for §“Benchmark”).
15. `grate.py:323/336` — `backboneCoords` never populated → empty pickle when enabled.
16. `statiticalAnalysis.py` — misspelled filename (non-importable) + hardcoded `Results/RyanPaper/overall.csv`.
17. FFT edge cases: `ops.py:31` (CLAHE divide-by-zero on constant image), `ops.py:293-294` (DC-peak fabricates `freq=√2`), `ops.py:286` (ring-mean div-by-zero on degenerate ring).

---

## 9. Onboarding friction (ranked)

- **P0 — broken default configs:** only `BO_200Evals.cfg` runs OOB; the rest point at non-shipped `DATA/`. Fix configs / add `example.cfg` + a clear "data_dir empty/missing" startup error.
- **P0 — un-installable lockfile:** `requirements.txt` has no wheels for Python ≥3.10 and pulls a heavy, unused geo stack that fails to build on Windows. Ship loosened top-level deps + `environment.yml`; the real dep set is ~15 packages (see §0).
- **P1 — Windows path bug (`main.py:26`)** crashes runs after dirs are created.
- **P1 — `bayesianOpt.py` hardcoded + POSIX-only:** literal `pths`, `subprocess.run(['python',...])` (use `sys.executable`), `os.system('rm -rf')`, `n_calls=300` hardcoded. Move to argparse/cfg.
- **P1 — no package / no `--help`:** positional `sys.argv` only; `python main.py` with no args → `IndexError`. Add argparse + `pyproject.toml` console-script.
- **P2 — POSIX-only README** (`source venv/bin/activate`), stale clone URL (bitbucket), no Windows section.
- **P2 — no tests / smoke test / logging:** bare `print`, per-image errors swallowed.
- **P2 — docs vs configs disagree:** `BO_training_steps.md` says `.tif` + `DATA/BO/ver#`; shipped data is `.png` under `Example/`.
- **P3 — no UI;** 0/1 int flags documented only in cfg comments; `result_display=1` headless calls `plt.show()` and may hang.

---

## 10. Feature-track feasibility

### (A) Gradient-based optimization — differentiability reality

**Verdict: naive autodiff through GRATEv2 will not work.** Two compounding blockers:

1. **Architectural:** the objective crosses a `subprocess` + **PNG round-trip** + **matplotlib rasterization** + `cv2.findContours` mask re-extraction + binary IoU. No autodiff-traceable graph from params to IoU exists.
2. **Op-level:** even in-memory, the pipeline is dominated by non-differentiable discrete ops — Otsu threshold (histogram argmax), cv2 morphology, `skeletonize` (iterative thinning), skan graph + degree test, connected-components labeling, KDTree 0/1 adjacency, ConvexHull, alpha-shape (Delaunay), `np.argmax` FFT peak — terminating in **binary IoU (zero gradient)**.

Of the 13 tunables: ~**4-5 differentiable-with-relaxation** (`blur_iteration`/`Blur_kernel_propCons` → continuous-σ Gaussian; `dspace_bandpass` → soft annular window; FFT is linear) and **~8 hard non-differentiable** (morphology kernels, all hard threshold/selection predicates, `cluster_size`, `powSpec_peak_thresh`, `thresh_area_factor`, `alpha_shape_factor`).

**Recommended path (priority order):**
1. **Swap the optimizer, not the gradient** — replace skopt GP-EI with **CMA-ES (pycma)** (or nevergrad) behind an `--optimizer {gp,cmaes}` flag. Gradient-free, handles mixed continuous/integer/box-constrained 13-D, robust on noisy non-convex landscapes, population-based (parallelizable), ~zero pipeline change. The honest 80/20 win. **Effort: 2–4 days.**
2. **Surrogate-gradient** — fit a smooth differentiable surrogate (GP/small NN) to `checkpoint.pkl` `(params→IoU)` history and take gradient/trust-region steps on the surrogate. **Effort: 1–2 weeks.**
3. **JAX differentiable-relaxation hybrid (research-grade)** — reimplement only the *front half* (Gaussian conv, sigmoid soft-threshold, log-sum-exp soft-morphology, soft FFT ring) in JAX to get gradients for the ~5 relaxable params; skeletonize/graph/alpha-shape stay in the gradient-free outer loop. **Effort: 2–4 months, uncertain payoff.**

**JAX vs Julia:** For step 1, **neither** — stay in Python with pycma. For the optional relaxation track, **JAX** (maps cleanly onto `jax.numpy`/`jax.scipy.signal` with `jit/grad/vmap`, runs on the same NOVA GPUs as Track B, interops with cupy/torch). **Julia (Zygote/Enzyme) not recommended** — full language rewrite, no out-of-box skan/alphashape/regionprops, second NOVA toolchain, and the non-differentiable majority gains nothing.

### (B) CUDA + multi-GPU

**Verdict: lower-risk, higher-ROI than Track A.** The pipeline is already image-independent and `dask-jobqueue` is already a (declared) dependency.

**Primary — image-level parallelism across NOVA GPUs/nodes:** replace `ProcessPoolExecutor` with a **dask-jobqueue `SLURMCluster`** (`processes=1`, `job_extra=['--gres=gpu:1']`, `cluster.scale(n)`), map over image files, pin one GPU per worker via `CUDA_VISIBLE_DEVICES`. Near-linear scaling. **Cap workers to #GPUs** (current `ProcessPoolExecutor()` defaults to all cores → GPU oversubscription). **Effort: 1–2 weeks** incl. GPU conda env + multi-node smoke test.

**Secondary — intra-image GPU front-half** via **cupy + RAPIDS cuCIM** (avoid `cv2.cuda` — pip OpenCV has no CUDA):

| Op | GPU option | Expected |
|----|-----------|----------|
| `cv2.blur` ×N loop | cupyx uniform_filter / fuse to one Gaussian | 10–50× |
| morphology close/open | cucim / cupyx grey_erosion/dilation | 10–30× |
| **skeletonize** | cuCIM where supported, else CPU | 2–10× or **0** (residual CPU bottleneck) |
| FFT d-spacing | cupy/torch FFT (only if batched) | 2–5×, low weight |
| label/regionprops | cuCIM (keeps data on-GPU) | 5–20× |
| KDTree+minDist | cuml NN / torch cdist | 2–10× (low priority) |

Keep blur→morph→label on-device to avoid 16-MP transfer-bound round-trips. **skeletonize is poorly GPU-served and stays the residual CPU cost — which is exactly why image-level parallelism comes first.** Do **not** write custom CUDA kernels — cupy/cuCIM cover every hot op. **Front-half port effort: 2–3 weeks.**

---

## 11. Dependency / compat risks

- **Python ceiling:** numpy 1.20.3, numba 0.54.1/llvmlite 0.37.0, opencv-python 3.4.16.57, scikit-image 0.18.3 have **Windows wheels only for cp37/cp38** → faithful baseline is **Python 3.8** (verified, §0). Modernization (bump to numpy≥1.24, numba≥0.58, opencv≥4.8, skimage≥0.21) must re-test the API usages flagged in §8 (#1, #4) and `skan`'s `skeleton_to_csgraph` return arity.
- **`sklearn==0.0`** (requirements.txt:84) hard-fails `pip install`. Remove.
- **`np.bool`** (ops.py:326) + **OpenCV-3 `findContours`** (bayesianOpt.py:185) tie the code to old NumPy/OpenCV; both break on a modernized stack — fix in tandem with any pin bump.
- **trimesh** must be `<4` under numpy 1.20 (NDArray import); pin `3.9.34` (§0).
- **Geo stack** (Fiona/rasterio/pyproj/Shapely 1.8) in `requirements.txt` is **unused** — drop it (it's the main Windows install blocker).
- **`descartes`** is deprecated (Shapely-2 incompatible) — only the alpha-shape *display* path uses it; `debug=0` baseline rarely hits it.
- **GPU env (Track B):** needs a fresh NOVA conda env (`cupy-cuda12x`, `cucim`, a CUDA module matching node GPUs).

---

## 12. Execution plan (branches / PRs)

Every change is gated against the locked baseline harness (§13).

**PR 0 — `fix/baseline-prereqs` (blocker for everything):** bugs #1–#5, #9, #14. Add `pyproject.toml` + argparse `--help`. Add the benchmark harness + golden baseline. *Gate: harness passes deterministically twice.*

**PR 1 — `chore/deps-and-onboarding`:** loosened `requirements.txt` (drop `sklearn==0.0`, geo stack), `environment.yml`, Windows README, repoint broken configs / add `example.cfg`, startup "data_dir missing/empty" error. *Gate: clean install on a modern Python + `python main.py example.cfg` runs.*

**Track 1 — `feat/cleanup-packaging`** (this is PR 0 + PR 1 + reorg into an installable package, structured logging, CLI no-UI mode; UI added last).

**Track 2 — `feat/gradient-opt`** (depends on PR 0): `feat/optimizer-cmaes` (pycma behind `--optimizer`), then optional `feat/surrogate-gradient`, then long-lived `research/jax-soft-fronthalf`. *Gate: CMA-ES matches/beats current BO-best IoU on `Example/validation` within harness.*

**Track 3 — `feat/cuda-multigpu`** (depends on PR 0; highest ROI): `feat/dask-slurm-images` (SLURMCluster, 1 GPU/worker, cap to #GPUs, unique scratch dirs), then `feat/cucim-fronthalf` (port blur+morph+label, keep skeletonize on CPU). *Gate: near-linear scaling on a 2-node×2-GPU NOVA smoke test; identical/within-tolerance CSV vs CPU baseline.*

**Ordering:** PR 0 → PR 1 unblock both tracks. Track 3 lands lowest-risk speedups; Track 2's CMA-ES is small and parallel, its JAX work stays a research branch gated on proving the relaxed objective tracks real IoU.

---

## 13. Benchmark / regression harness (lock baseline before changes)

Measured on `Example/` (1–2 train images = smoke; full 6 val = baseline). Lives in `tests/`.

1. **Determinism gate** — run `main.py BO_200Evals.cfg` twice, diff `overall_dspace_1.9.csv`. Must be byte-identical *after* seeding `pick_unique_colors` (bug #9). Record any residual non-determinism (ProcessPool ordering, FFT).
2. **Runtime** — wall-clock total + per-stage (flip `timeit` filter, bug #14): BlurThresh, Skeletonize, AdjacencyMat, evaluateDspacing, PlottingAndSaving. → `tests/baseline/timings.json`.
3. **IoU** — `bayesianOpt.compute_iou` (after fixing #4) on `Example/validation` vs `groundTruth/Masks`, per-image + mean. → `iou.json`.
4. **Crystal counts** — per-image row counts + total across 6 val images. Cheapest regression signal. → `counts.json`.
5. **Numeric tolerances** — mean/median d-spacing (nm), mean area (nm²), mean major/minor axis. Future changes assert within tolerance (±1e-3 for refactors; looser for GPU numeric-parity ports). → `numeric.json`.

Golden artifacts committed under `tests/baseline/`; a `make baseline-check` (or pytest) re-runs and diffs.

---

## Appendix — agent/dev notes

- The analysis backing this doc came from a 10-agent workflow (subsystem mappers + bug/friction/feasibility assessors). Re-run via the saved workflow script if deep re-mapping is needed.
- When editing, match the surrounding code's style (this codebase uses aligned-assignment formatting and `@timeit` decorators on stage methods).
- `tests/_env_smoke.py` verifies the baseline env imports.
