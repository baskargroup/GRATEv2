# GRATEv2: Automated HRTEM Image Analysis Framework 
[**Paper Link**](https://arxiv.org/abs/2411.03474)

**GRATEv2** (GRaph-based Analysis of TEM) is an open-source computational framework designed for automated analysis and detection of crystalline structures in High-Resolution Transmission Electron Microscopy (HRTEM) images. This tool helps material scientists, chemists, and engineers study the microstructure of conjugated polymers and other materials at the nanoscale.



## Key Features

1. **Image Processing-Based Analysis**  
   - **Parameterized Pipeline**: `main.py` provides a configurable image processing pipeline that detects and characterizes crystals in HRTEM images.  
   - **Configurable Parameters**: Users control algorithm behavior via a config file (default location: `configFiles/`). Parameters include morphological kernel sizes, threshold values, d-spacing references, etc.

2. **Bayesian Optimization**  
   - **Automated Parameter Tuning**: `bayesianOpt.py` leverages Bayesian optimization to find optimal parameters, minimizing manual tuning efforts.  
   - **IoU-Based or Custom Loss**: By default, uses Intersection over Union (IoU) to evaluate performance. Users can extend the loss function to incorporate orientation angles, centroid alignment, etc.

3. **Comprehensive Structural Feature Extraction**  
   - **Crystal Properties**: Extracts crystal attributes such as d-spacing, orientation angles, aspect ratios, and intercrystalline correlations.  
   - **Graph-Based Detection**: Once skeleton-based features are extracted, the pipeline constructs a graph to cluster connected skeletal segments into distinct crystals.

4. **Batch-Based Incremental Analysis**  
   - **Iterative Updates**: Integrates Bayesian optimization with iterative parameter updates, using chosen metrics (e.g., IoU) for detection performance.  
   - **Wasserstein Distance Thresholds**: When analyzing data in batches, different batch sizes can be set, affecting how quickly the distribution converges.


## Repository Structure

- **`main.py`**  
    - **Purpose**: Primary script for image processing analysis.  
    - **Usage**: Requires a config file (e.g., `BO_200Evals.cfg`) specifying input paths, output paths, and algorithm parameters.  
    - **Notes**: Processes HRTEM images and outputs detected crystals along with computed features.  

- **`bayesianOpt.py`**  
    - **Purpose**: Performs Bayesian optimization to identify optimal parameter sets for `main.py`.  
    - **Paths**: Users should update path variables inside `bayesianOpt.py` (e.g.`pths['trn_rpth']`, `pths['val_rpth']`) before running.  
    - **Loss/Metric**: By default uses IoU, but can be changed in the `objective()` function if a more sophisticated metric is desired.  
    - **Iteration Controls**: Modify `n_calls` and `n_initial_points` to set the number of optimization steps and initial random evaluations.

- **`requirements.txt`**  
    - **Purpose**: Lists Python dependencies for creating a reproducible environment.  
    - **Usage**: `pip install -r requirements.txt`

- **`vggAnnotatorCSVRead.py`**  
    - **Purpose**: Converts VGG Image Annotator CSV outputs into binary masks for ground truth.  
    - **Usage**: Adjust path variables (e.g., `base_dir_rpath`, `annotation_csv_fname`) to point to your annotation data.  
    - **Result**: Produces masks used in evaluating detection performance or training Bayesian optimization.

- **Configuration Files** (e.g., `BO_200Evals.cfg`, `manual.cfg`)  
    - **Purpose**: Specify algorithm parameters and paths.  
    - **Usage**: 
        - `data_dir` and `base_result_dir`: For input and output directories.  
        - Algorithm parameters (e.g., morphological settings, d-spacing references).  
        - Optional modes (`debug`, `save_BB`, `result_display`) to control additional outputs.  
    - **Recommendation**: Rename or create new config files to differentiate between manual selection and Bayesian-optimized parameters (e.g., `manual.cfg`, `BO_200Evals.cfg`).


## Quick start

```bash
git clone https://github.com/baskargroup/GRATEv2.git
cd GRATEv2

# Option A — conda (recommended; one command, pinned & verified)
conda env create -f environment-baseline.yml
conda activate gratev2

# Option B — pip (Python 3.8/3.9)
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                     # optional: installs the `grate` command

# Run on the bundled example data (6 HRTEM micrographs):
python main.py example.cfg          # or, if pip-installed:  grate example.cfg
python main.py --help               # full CLI
```

Outputs (per-crystal CSVs + annotated overlays) land in
`Example/validation/output/manual_para/version_N/`.

> **Windows:** the conda option above is the most reliable. Use `venv\Scripts\activate`
> to activate a venv. All commands work in PowerShell.

> **Python version:** the pinned scientific stack supports **Python 3.8 / 3.9**. See
> `CLAUDE.md` §11 for the remaining step (a `skan` API port) needed to move to 3.10+.

## Installation (details)

- `requirements.txt` — the real, minimal dependency set (the old 97-line file pulled an
  unused geospatial stack that fails to build on Windows; that's gone).
- `requirements-baseline.txt` / `environment-baseline.yml` — the exact pinned versions
  used to reproduce the benchmark baseline in `tests/`.
- `pip install -e .` registers the `grate` console command (see `pyproject.toml`).
## Usage

1. Running the Image Processing Algorithm
    1.	Update Config File
        -	Choose a config file inside the configFiles directory (e.g., BO_200Evals.cfg).
        -	Edit data_dir (path to input images) and base_result_dir (path to store output) to point to your data.
        -	If you have Bayesian-optimized parameters, you can keep them in the config file; otherwise, you can manually adjust them.
    2.	Run Analysis
          ```bash
          python main.py BO_200Evals.cfg
          ```
        -	The script processes images found in data_dir, detects crystals, and saves results under base_result_dir.

2. Performing Bayesian Optimization
    1.	Adjust bayesianOpt.py
        -	Update path variables for `pths['trn_rpth']`, `pths['val_rpth']`.
        -	Modify n_calls (total optimization steps) and n_initial_points (random initial exploration) in the gp_minimize function if needed.
    2.	Run Bayesian Optimization
          ```bash
          python bayesianOpt.py
          ```

        -	Tests various parameter sets, calling main.py for each set.
        -	Saves best parameter sets, convergence plots, and results in the specified output directory.

    3.	(Optional) Custom Loss
        -	In bayesianOpt.py, the objective() function uses an IoU-based metric by default.
        -	Users can extend or replace it with orientation-based or centroid-based measures, especially if crystals exhibit complex overlaps or require finer detection fidelity.

3. Preparing Ground Truth Annotations
    1.	Annotation Tool
        -	Use the VGG Image Annotator to label crystals in HRTEM images.
        -	Save the resulting CSV in the relevant directory.
    2.	Convert CSV Annotations
          ```bash
          python vggAnnotatorCSVRead.py
          ```
        -	Modifies the CSV into binary masks for evaluating detection performance.
        -	Update base_dir_rpath and annotation_csv_fname in vggAnnotatorCSVRead.py to point to your data.

    3.	Validation and Testing
        -	Place generated masks in the correct groundTruth location.
        -	Use bayesianOpt.py or manual evaluation to measure performance on annotated data.


## Customization
1.	Loss Function
	-	Extend or replace the default IoU metric in the objective() function of bayesianOpt.py.
	-	Incorporate orientation angles, area mismatch, centroid differences, etc., for more sophisticated tasks.
2.	Modes and Parameters
	-	In the config file, debug, save_BB, result_display, etc., can be toggled to produce additional outputs or intermediate debug data.

## Contributing

We welcome contributions, such as issues, pull requests, or feature suggestions. Please open an issue to discuss proposed changes before submitting a PR. For any questions or feedback, feel free to reach out to the authors.

  - Dhruv Gamdha (dgamdha@iastate.edu)
  - Basar Ganapathysubramanian (baskarg@iastate.edu)

## License

This project is licensed under the [MIT LICENSE](LICENSE), making it freely available and modifiable.

## Citation

If you use GRATEv2 in your research, please cite our work:

```bibtex
@article{gamdha2024computational,
title={GRATEv2: Computational Tools for Real-time Analysis of High-throughput High-resolution TEM (HRTEM) Images of Conjugated Polymers},
author={Gamdha, Dhruv and Fair, Ryan and Krishnamurthy, Adarsh and Gomez, Enrique and Ganapathysubramanian, Baskar},
journal={arXiv preprint arXiv:2411.03474},
year={2024}
}
```

GRATEv2 aims to provide a robust, user-friendly framework for advanced HRTEM analysis, fostering deeper insights into crystalline microstructures. Please reach out with any questions or suggestions. Happy analyzing!

