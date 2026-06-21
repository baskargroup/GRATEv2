"""
Distributed, multi-GPU runner for GRATEv2.

Each HRTEM image is processed independently (``ImageProcessor.GRATE`` is fully
image-parallel), so the natural scaling axis is **one image per worker, one GPU per
worker**. This runner replaces ``main.py``'s single-node ``ProcessPoolExecutor`` with a
choice of backends:

  * ``--backend local``  multiprocessing pool on one node; images are round-robin
                         assigned across the node's GPUs (``CUDA_VISIBLE_DEVICES`` /
                         ``cupy.cuda.Device``).
  * ``--backend slurm``  dask-jobqueue ``SLURMCluster``; each worker is a SLURM job that
                         requests one GPU, so the run fans out across many GPUs on
                         multiple nodes of an HPC cluster (e.g. NOVA). Requires
                         ``dask-jobqueue`` (see requirements-gpu.txt) and is intended to
                         run from a login node.

The front-half ops (blur + morphology) run on the GPU via gpu_ops; everything else runs
on CPU. Output layout (version_N/CSV, Images, overall CSV) is identical to ``main.py``.

Examples
--------
    # one node, use all visible GPUs, GPU-accelerated:
    python run_multigpu.py example.cfg --backend local --gpus 0,1

    # HPC: 8 single-GPU SLURM workers across the cluster's gpu partition:
    python run_multigpu.py example.cfg --backend slurm --workers 8 \
        --slurm-partition gpu --slurm-gres gpu:1 --slurm-time 02:00:00

See docs/HPC.md for NOVA-specific setup and `slurm/grate_multigpu.slurm`.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import libconf
import pandas as pd

import gpu_ops
import main as grate_main
from utils import pick_unique_colors

log = logging.getLogger("grate.multigpu")
ACCEPTED_FORMATS = ['.tif', '.tiff', '.png']


# --------------------------------------------------------------------------- workers
def _process_one(file_path, parameters, last_run, gpu_id):
    """Pin to a GPU (if any) and run the full pipeline on one image. Picklable."""
    if gpu_id is not None:
        gpu_ops.set_device(gpu_id)
    return grate_main.run_image_processor(Path(file_path), parameters, last_run)


def _list_images(data_dir: Path):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")
    files = sorted(p for p in data_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in ACCEPTED_FORMATS)
    if not files:
        raise FileNotFoundError(f"No images found in {data_dir}")
    return files


# --------------------------------------------------------------------------- backends
def run_local(image_files, parameters, last_run, gpu_ids, workers):
    """Multiprocessing pool on one node, round-robin GPU assignment."""
    import multiprocessing as mp

    n = workers or max(1, len(gpu_ids))
    log.info("local backend: %d worker(s) over GPUs %s", n, gpu_ids or "[CPU]")
    tasks = []
    for i, f in enumerate(image_files):
        gpu = gpu_ids[i % len(gpu_ids)] if gpu_ids else None
        tasks.append((str(f), parameters, last_run, gpu))
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n) as pool:
        return pool.starmap(_process_one, tasks)


def run_slurm(image_files, parameters, last_run, args):
    """dask-jobqueue SLURMCluster: one single-GPU SLURM job per worker, multi-node."""
    from dask_jobqueue import SLURMCluster
    from dask.distributed import Client

    job_extra = [f"--gres={args.slurm_gres}"]
    if args.slurm_account:
        job_extra.append(f"--account={args.slurm_account}")
    cluster = SLURMCluster(
        queue=args.slurm_partition,
        cores=args.slurm_cores,
        processes=1,                 # one worker (=> one GPU) per SLURM job
        memory=args.slurm_mem,
        walltime=args.slurm_time,
        job_extra_directives=job_extra,
        job_script_prologue=[c for c in (args.slurm_prologue or [])],
    )
    log.info("SLURM job script:\n%s", cluster.job_script())
    cluster.scale(jobs=args.workers)
    client = Client(cluster)
    log.info("Waiting for %d SLURM worker(s) to start...", args.workers)
    client.wait_for_workers(1)

    futures = [client.submit(_process_one, str(f), parameters, last_run, 0, pure=False)
               for f in image_files]
    results = client.gather(futures)
    client.close()
    cluster.close()
    return results


# --------------------------------------------------------------------------- driver
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="grate-multigpu",
        description="Distributed multi-GPU GRATEv2 runner (local or SLURM/HPC).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("config", help="config file name inside configFiles/")
    p.add_argument("--backend", choices=["local", "slurm"], default="local")
    p.add_argument("--gpus", default=None,
                   help="local: comma-separated GPU ids (e.g. 0,1). Default: all visible.")
    p.add_argument("--workers", type=int, default=None,
                   help="local: pool size (default = #gpus); slurm: number of single-GPU jobs")
    p.add_argument("--no-gpu", action="store_true",
                   help="distribute across processes but keep the CPU op backend")
    # SLURM options
    p.add_argument("--slurm-partition", default="gpu")
    p.add_argument("--slurm-gres", default="gpu:1")
    p.add_argument("--slurm-cores", type=int, default=4)
    p.add_argument("--slurm-mem", default="32GB")
    p.add_argument("--slurm-time", default="02:00:00")
    p.add_argument("--slurm-account", default=None)
    p.add_argument("--slurm-prologue", action="append",
                   help="shell line(s) to run before each worker (e.g. 'module load cuda')")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def resolve_gpu_ids(args):
    if args.no_gpu:
        return []
    if args.gpus:
        return [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    if gpu_ops.gpu_available():
        import cupy as cp
        return list(range(cp.cuda.runtime.getDeviceCount()))
    return []


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    log.info("GPU backend: %s", gpu_ops.device_summary())

    project_path = Path(__file__).parent.resolve()
    cfg_path = project_path / "configFiles" / args.config
    with cfg_path.open() as f:
        config = dict(libconf.load(f))
    config["use_gpu"] = 0 if args.no_gpu else 1

    gpu_ids = resolve_gpu_ids(args)
    if not args.no_gpu and not gpu_ids:
        log.warning("No CUDA GPUs found; running on CPU (op backend falls back).")
        config["use_gpu"] = 0

    dspace_list = config["dspace_nm"]
    crys_colors = pick_unique_colors(len(dspace_list))

    first_run, parameters = True, None
    for i, dspace_nm in enumerate(dspace_list):
        if first_run:
            parameters, data_dir = grate_main.setup_directories_and_parameters(
                project_path, config, dspace_nm, crys_colors[i], cfg_path.name)
            first_run = False
        else:
            parameters, data_dir, _ = grate_main.prepare_parameters(
                config, project_path, parameters["result directory"], dspace_nm, crys_colors[i])
        last_run = (dspace_nm == dspace_list[-1])

        image_files = _list_images(data_dir)
        log.info("Processing %d image(s) at d-space %s", len(image_files), dspace_nm)

        if args.backend == "slurm":
            results = run_slurm(image_files, parameters, last_run, args)
        else:
            results = run_local(image_files, parameters, last_run, gpu_ids, args.workers)

        df_overall = pd.concat([r for r in results if r is not None], ignore_index=True) \
            if results else pd.DataFrame()
        df_overall = df_overall.round(2)
        grate_main.write_to_overallCSV(parameters["result directory"], dspace_nm, df_overall)
        grate_main.write_to_color(parameters["result directory"], dspace_nm, parameters["crystal color"])

    log.info("Done. Results under %s", parameters["result directory"])


if __name__ == "__main__":
    main()
