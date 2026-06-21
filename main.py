import argparse
import logging
import sys
import pandas as pd
import libconf
from pathlib import Path
from utils import (createVersionDirectory, CreateDirectories, calculate_pixel_size,
                   timeit, pick_unique_colors, CRYSTAL_COLUMNS)
from grate import ImageProcessor
from concurrent.futures import ProcessPoolExecutor

# Constants
ACCEPTED_FORMATS = ['.tif', '.tiff', '.png']

log = logging.getLogger("grate")


def parse_args(argv=None):
    """CLI for the GRATEv2 image-processing pipeline (no-UI / headless mode)."""
    p = argparse.ArgumentParser(
        prog="grate",
        description="GRATEv2 - automated HRTEM crystal detection. Runs the pipeline "
                    "over every image in a config's data_dir and writes per-crystal "
                    "CSVs + annotated overlays under base_result_dir/version_N/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("config", help="config file name inside configFiles/ (e.g. BO_200Evals.cfg)")
    p.add_argument("dspace", nargs="?", type=float, default=None,
                   help="optional dspace_nm override (else taken from the config)")
    p.add_argument("--no-parallel", dest="parallel", action="store_false",
                   help="process images serially (easier to debug; default is parallel)")
    p.add_argument("--verbose", "-v", action="store_true", help="verbose (DEBUG) logging")
    return p.parse_args(argv)


def load_config(args):
    """Load and validate the configuration file from the parsed CLI args."""
    project_path = Path(__file__).parent.resolve()
    config_file_path = project_path / 'configFiles' / args.config
    if not config_file_path.is_file():
        available = ", ".join(sorted(p.name for p in (project_path / 'configFiles').glob('*.cfg')))
        raise FileNotFoundError(
            f"Config not found: {config_file_path}\nAvailable configs: {available}")

    config_file_name = config_file_path.name
    with config_file_path.open() as f:
        config = libconf.load(f)

    if args.dspace is not None:
        log.info("Overriding dspace_nm with command-line value %s", args.dspace)
        config['dspace_nm'] = args.dspace

    return config, project_path, config_file_name
    
def prepare_parameters(config, project_path, version_result_dir, dspace_nm, crys_color):
    """Prepare parameters for processing."""
    
    dspace_pix = calculate_pixel_size(dspace_nm, config['pix_2_nm'])
    
    data_dir    = project_path / str(config['data_dir'])
    
    resolution_params = {
        'd space nm'        : dspace_nm,
        'd space pix'       : dspace_pix,
        'pix to nm'         : config['pix_2_nm'],
    }
    
    image_processing_params = {
        'blur iterations'   : config['blur_iteration'],
        'blur k size'       : calculate_pixel_size(config['Blur_kernel_propCons'], dspace_pix),
        'closing k size'    : config['closing_k_size'],
        'opening k size'    : config['opening_k_size'],
        'backbone threshold length'     : calculate_pixel_size(config['pixThresh_propCons'], dspace_pix),
        'ellipse pixel size'            : calculate_pixel_size(config['ellipse_len_propCons'], dspace_pix),
        'ellipse threshold aspect ratio': config['ellipse_aspect_ratio'],
        'adjacency threshold distance'  : calculate_pixel_size(config['thresh_dist_propCons'], dspace_pix),
        'adjacency threshold angle'     : config['thresh_theta'],
        'cluster threshold size'        : config['cluster_size'],
        'd space bandpass'              : config['dspace_bandpass'],
        'pow spec peak vs mean factor'  : config['powSpec_peak_thresh'],
        'threshold area factor'         : config['thresh_area_factor'],
        'crystal color'                 : crys_color,
        'alpha shape factor'            : config['alpha_shape_factor'],
    }

    filesystem_params = {
        'Project path'          : project_path,
        'result directory'      : version_result_dir,
        'result image directory': version_result_dir / "Images",
        'result CSV directory'  : version_result_dir / "CSV",
        'result annotation directory': version_result_dir / "Annotations",
        'result backbone coords': version_result_dir / "BackboneCoord",
        'Data directory'        : data_dir,
        'Mask directory'        : version_result_dir / 'Masks',
        # 'Base result directory' : version_result_dir,
        'save image format'     : '.png'
    }

    miscellaneous_params = {
        'debug': config['debug'],
        'save bounding box'     : config['save_BB'],
        'save backbone coords'  : config['save_backbone_coords'],
        'show final image'      : config['result_display'],
        'display image scaling' : config['image_scale_percent'],
        'bayesian opt run'      : config['bayesian_opt_run'],
    }

    parameters = {**resolution_params, **image_processing_params, **filesystem_params, **miscellaneous_params}
    
    directories = [
        parameters['result directory'],
        parameters['result CSV directory'],
        parameters['result image directory'],
        parameters['result backbone coords'] if parameters['save backbone coords'] == 1 else None,
        parameters['result annotation directory'] if parameters['save bounding box'] == 1 else None,
        parameters['Mask directory']
    ]
    
    return parameters, data_dir, directories
    
def setup_directories_and_parameters(project_path, 
                                     config, 
                                     dspace_nm, 
                                     crys_color,
                                     config_file_name):
    """Setup directories and prepare parameters."""
    
    version_result_dir = createVersionDirectory(project_path / str(config['base_result_dir']), 
                                                'version')
    
    parameters, data_dir, directories = prepare_parameters(config, 
                                                           project_path, 
                                                           version_result_dir, 
                                                           dspace_nm, 
                                                           crys_color)
    
    CreateDirectories(directories)
    
    # with open(version_result_dir / 'config.cfg', 'w') as config_file:
    with open(version_result_dir / config_file_name, 'w') as config_file:
        config_file.write(f"# Created on {pd.Timestamp.now()}\n")
        libconf.dump(config, config_file)
        
    return parameters, data_dir

def run_image_processor(file_path, parameters, last_run):
    try:
        log.info("Processing image: %s", file_path.name)
        processor = ImageProcessor(file_path, parameters, last_run)
        df_crystal_props = processor.GRATE()
        return df_crystal_props
    except Exception:
        # Surface the full traceback instead of swallowing it (bug #7): a per-image
        # failure no longer silently drops the image and makes a partial run look clean.
        log.exception("FAILED processing %s — image skipped", file_path.name)
        return pd.DataFrame()
            
def write_to_overallCSV(result_dir, dspace_nm, df_overall):
    
    csvFileName = f"overall_dspace_{dspace_nm}.csv"
    
    overall_csv_path = result_dir / csvFileName
    if overall_csv_path.exists():
        log.info("Appending to %s", overall_csv_path.name)
        df_overall.to_csv(overall_csv_path, mode='a', header=False, index=False)
    else:
        log.info("Creating %s", overall_csv_path.name)
        df_overall.to_csv(overall_csv_path, mode='w', index=False)

def write_to_color(result_dir, dspace_nm, crystal_color):

    color_path = result_dir / 'color.txt'
    if color_path.exists():
        with open(color_path, 'a') as readme_file:
            readme_file.write(f"\n\nD-Space: {dspace_nm}\nCrystal Color: {crystal_color}")
    else:
        with open(color_path, 'w') as readme_file:
            readme_file.write(f"D-Space: {dspace_nm}\nCrystal Color: {crystal_color}")
            
def process_image(data_dir, parameters, last_run, run_parallel=True):

    df_overall = pd.DataFrame(columns=CRYSTAL_COLUMNS)

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"data_dir does not exist: {data_dir}\n"
            f"Check 'data_dir' in your config (the bundled data lives under Example/; "
            f"most configs ship pointing at a non-existent DATA/ tree).")

    image_files = [file_path for file_path in data_dir.iterdir()
                   if file_path.is_file() and file_path.suffix.lower() in ACCEPTED_FORMATS]

    if not image_files:
        raise FileNotFoundError(
            f"No images ({', '.join(ACCEPTED_FORMATS)}) found in data_dir: {data_dir}")
    log.info("Found %d image(s) in %s", len(image_files), data_dir)

    if run_parallel:
        with ProcessPoolExecutor() as executor:
            results = list(executor.map(run_image_processor, 
                                        image_files, 
                                        [parameters] * len(image_files), 
                                        [last_run] * len(image_files)))
            executor.shutdown( wait=True )

        for result in results:
            df_overall = pd.concat([df_overall, result], ignore_index=True)
    else:
        for file_path in image_files:
            df_crystal_props = run_image_processor(file_path, 
                                                   parameters, 
                                                   last_run)
            df_overall = pd.concat([df_overall, df_crystal_props], 
                                   ignore_index=True)
    
    df_overall = df_overall.round(2)
        
    return df_overall
            
@timeit
def main(argv=None):

    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config, project_path, config_file_name = load_config(args)

    first_run = True
    last_run = False
    dspace_nm_list = config['dspace_nm']
    log.info("d-space list: %s", dspace_nm_list)

    crys_colors = pick_unique_colors(len(dspace_nm_list))

    for i, dspace_nm in enumerate(dspace_nm_list):
        log.info("d-space: %s", dspace_nm)

        if first_run:
            parameters, data_dir = setup_directories_and_parameters(project_path, 
                                                                    config, 
                                                                    dspace_nm, 
                                                                    crys_colors[i],
                                                                    config_file_name)
            first_run = False
        else:
            parameters, data_dir, _ = prepare_parameters(config, 
                                                      project_path, 
                                                      parameters['result directory'], 
                                                      dspace_nm, 
                                                      crys_colors[i])
            
        if dspace_nm == dspace_nm_list[-1]:
            last_run = True
            
        df_overall = process_image(data_dir,
                                   parameters,
                                   last_run,
                                   run_parallel=args.parallel)
        
        write_to_overallCSV(parameters['result directory'], 
                            parameters['d space nm'], 
                            df_overall)
        write_to_color(parameters['result directory'], 
                       parameters['d space nm'], 
                       parameters['crystal color'])
    
if __name__ == "__main__":
    main()
