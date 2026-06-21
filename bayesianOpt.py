import numpy as np
import glob
import cv2
import skopt
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
from skopt.plots import plot_convergence, plot_objective, plot_evaluations
import matplotlib.pyplot as plt
import pathlib as pl
import libconf
import subprocess
import os
import pickle
import shutil
import tempfile

# Constants
ACCEPTED_FORMATS = ['.tif', '.tiff', '.png']

param_space = [
    Integer(5   ,   20  ,   name='blur_iteration'       ,   dtype= int),
    Real(   0.1 ,   0.5 ,   name='Blur_kernel_propCons' ,   dtype= float),
    Integer(1   ,   20  ,   name='closing_k_size'       ,   dtype= int),
    Integer(1   ,   20  ,   name='opening_k_size'       ,   dtype= int),
    Real(   0.0 ,   1.0 ,   name='pixThresh_propCons'   ,   dtype= float),
    Real(   0.5 ,   5.0 ,   name='ellipse_len_propCons' ,   dtype= float),
    Real(   2.0 ,   7.0 ,   name='ellipse_aspect_ratio' ,   dtype= float),
    Real(   1.0 ,   5.0 ,   name='thresh_dist_propCons' ,   dtype= float),
    Real(   5.0 ,   15.0,   name='thresh_theta'         ,   dtype= float),
    Integer(1   ,   10  ,   name='cluster_size'         ,   dtype= int),
    Real(   0.1 ,   0.5 ,   name='dspace_bandpass'      ,   dtype= float),
    Real(   1.0 ,   1.5 ,   name='powSpec_peak_thresh'  ,   dtype= float),
    Real(   1.0 ,   5.0 ,   name='thresh_area_factor'   ,   dtype= float),
    ]

pths = {
    'prj_fpth'  : pl.Path(__file__).parent.resolve(),
    'trn_rpth'  : 'Example/training',
    'val_rpth'  : 'Example/validation',
    'run_tmplt' : 'version_{}',
    'cfg_rpth'  : 'configFiles/BO.cfg',
    }

# training and validation sub directories as dict
trn_subD = {
    'gt'    : 'groundTruth',
    'inp'   : 'input',
    'eval'  : 'evaluations',
}
val_subD = {
    'gt'    : 'groundTruth',
    'inp'   : 'input',
    'out_BO': 'output/BO_para',
    'out_man': 'output/manual_para',
}
run_subD = {
    'img'   : 'Images',
    'mask'  : 'Masks',
}

def checkDirStructure():
    '''
    Expected directory structure:
    |--baseTrainDir/
        |--groundTruth/             # Check if exists else error
            |--Images/              # Check if exists else error
            |--Masks/               # Check if exists else error
        |--input/                   # Check if exists else error
            |--img1.tif
            |--img2.tif
            |--...
        |--evaluations/             # Check if exists else error
            |--version_1/           # Created by the gratev2 main.py
            |--version_2/           # Created by the gratev2 main.py
            |--...
            
    |--baseValDir/
        |--groundTruth/             # Check if exists else error
            |--Images/              # Check if exists else error
            |--Masks/               # Check if exists else error
        |--input/                   # Check if exists else error
            |--img1.tif
            |--img2.tif
            |--...
        |--output/                  # Check if exists else error
            |--BO_para/             # Check if exists else error
                |--version_1/       # Created by the gratev2 main.py
                    |--Images/
                    |--Masks/
            |--manual_para/         # Check if exists else error
                |--version_1/       # Created by the gratev2 main.py
                    |--Images/
                    |--Masks/
    '''
    # Check if the training directories exist
    for key, value in trn_subD.items():
        if not (pths['prj_fpth'] / pths['trn_rpth'] / value).exists():
            raise FileNotFoundError(f"Error: Training directory not found: {value}")
        
        if key == 'gt': 
            for _, runSubDir in run_subD.items():
                if not (pths['prj_fpth'] / pths['trn_rpth'] / value / runSubDir).exists():
                    raise FileNotFoundError(f"Error: Training sub-directory not found: {runSubDir}")
            
    # Check if the validation directories exist
    for key, value in val_subD.items():
        if not (pths['prj_fpth'] / pths['val_rpth'] / value).exists():
            raise FileNotFoundError(f"Error: Validation directory not found: {value}")
        
        if key == 'gt':
            for _, runSubDir in run_subD.items():
                if not (pths['prj_fpth'] / pths['val_rpth'] / value / runSubDir).exists():
                    raise FileNotFoundError(f"Error: Validation sub-directory not found: {runSubDir}")
            
    print("Directory structure check passed.")

def createConfigFile(configFilePath, 
                     configDict, 
                     trainingRun = True):
    
    if trainingRun:
        configDict['data_dir']          = str(pl.Path(pths['trn_rpth']) / trn_subD['inp'])
        configDict['base_result_dir']   = str(pl.Path(pths['trn_rpth']) / trn_subD['eval'])
    else:
        configDict['data_dir']          = str(pl.Path(pths['val_rpth']) / val_subD['inp'])
        configDict['base_result_dir']   = str(pl.Path(pths['val_rpth']) / val_subD['out_BO'])
    
    configDict['dspace_nm'] = [1.9]
    configDict['pix_2_nm']  = 78.5
    
    configDict['debug']                 = configDict.get('debug', 0)
    configDict['bayesian_opt_run']      = configDict.get('bayesian_opt_run', True)
    configDict['save_BB']               = 0
    configDict['save_backbone_coords']  = 0
    configDict['result_display']        = 0
    configDict['image_scale_percent']   = 50
    configDict['alpha_shape_factor']    = 0.002
    
    # Adding post processing parameters
    configDict['post_processing'] = {
        'ds_lower_bound'        : 1.5,
        'ds_upper_bound'        : 2.8,
        'threshold_area_factor' : 7,
        }
    
    with open(configFilePath, 'w') as configFile:
        libconf.dump(configDict, 
                     configFile)
        configFile.close()

def genMaskFromAnnotationFile(image,
                              output_path,
                              threshold_value=10):
    """
    Extracts colored annotations (crystal outlines) from an RGB TEM image with a grayscale background,
    fills the inside of the annotations, and outputs a binary image where the annotations are white (filled)
    and the background is black.

    Parameters:
    - image (numpy.ndarray): The input RGB TEM image array with crystal annotations.
    - output_path (str): Path to save the output binary image.
    - threshold_value (int): Threshold value for detecting non-grayscale pixels.

    Returns:
    - binary_filled (numpy.ndarray): The binary image array with filled annotations as white and background as black.
    """

    if image is None:
        raise ValueError(f"Error: Could not read the image.")

    image_float = image.astype(np.float32)

    B, G, R = cv2.split(image_float)

    diff_RG = cv2.absdiff(R, G)
    diff_RB = cv2.absdiff(R, B)
    diff_GB = cv2.absdiff(G, B)

    max_diff = cv2.max(diff_RG, cv2.max(diff_RB, diff_GB))

    _, binary_image = cv2.threshold(max_diff, threshold_value, 255, cv2.THRESH_BINARY)

    binary_image = binary_image.astype(np.uint8)

    # Version-agnostic unpacking (bug #4): OpenCV 3.x returns (img, contours, hierarchy);
    # OpenCV 4.x returns (contours, hierarchy). Taking the last two works for both.
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2:]

    # Create a mask of the same size as the image, initialized to white (255)
    mask = np.ones_like(binary_image) * 255  # White background

    # Fill the contours on the mask
    cv2.drawContours(mask, contours, -1, color=0, thickness=cv2.FILLED)
    
    # Invert the binary image so that annotations are white (255) and background is black (0)    
    mask = cv2.bitwise_not(mask)

    # Save the filled binary image
    cv2.imwrite(str(output_path), mask)

    return mask

def generateMasks(inputDirPath,
                          outputDirPath,
                          threshold_value=10):
    
    # Check input and output directories
    if not inputDirPath.exists():
        raise FileNotFoundError(f"Error: Input directory not found: {inputDirPath}")
    
    if not outputDirPath.exists():
        outputDirPath.mkdir(parents=True, exist_ok=True)
    
    annotatedImagesPath = [file_path for file_path in inputDirPath.iterdir() 
                   if file_path.is_file() and file_path.suffix in ACCEPTED_FORMATS]
    
    for i, annotatedImagePath in enumerate(annotatedImagesPath):
        annotatedImg = cv2.imread(str(annotatedImagePath))
        maskImagePath = outputDirPath / annotatedImagePath.name
        genMaskFromAnnotationFile(annotatedImg, maskImagePath, threshold_value)

# Placeholder functions for loading data
def load_images(image_folder):
    image_files = glob.glob(f"{image_folder}/*.png")  # Adjust extension if needed
    images = [cv2.imread(f) for f in image_files]
    return images

def load_annotations(annotation_folder):
    annotation_files = glob.glob(f"{annotation_folder}/*.png")
    annotations = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in annotation_files]
    return annotations

def updateTemplateIndex(baseDirPathObj, 
                        versionDirTemplate, 
                        versionIndex):
    if versionIndex <= 0:
        versionIndex = 0
        while True:
            versionIndex += 1
            if not (baseDirPathObj / versionDirTemplate.format(versionIndex)).exists():
                break
    return versionIndex - 1

# # Previous Loss function used for run_3
# def compute_iou(detectedDirPath, groundTruthDirPath):
    
#     imagesNames = [file_path.name for file_path in detectedDirPath.iterdir() 
#                     if file_path.is_file() and file_path.suffix in '.png']
    
#     IoU = []
#     for imageName in imagesNames:
#         detected = cv2.imread(str(detectedDirPath / imageName), cv2.IMREAD_GRAYSCALE)
#         ground_truth = cv2.imread(str(groundTruthDirPath / imageName), cv2.IMREAD_GRAYSCALE)
#         intersection = np.logical_and(detected, ground_truth)
#         union = np.logical_or(detected, ground_truth)
#         iou = np.sum(intersection) / np.sum(union)
#         IoU.append(iou)
    
#     return np.mean(IoU)

def compute_iou(detectedDir_fpath, 
                groundTruthDir_fpath, 
                get_iou_list=False):
    
    imagesNames = [file_path.name for file_path in detectedDir_fpath.iterdir()
                    if file_path.is_file() and file_path.suffix.lower() == '.png']
    IoU = None
    if get_iou_list:
        IoU = {}
    else:
        IoU = []
        
    for imageName in imagesNames:
        detected = cv2.imread(str(detectedDir_fpath / imageName), cv2.IMREAD_GRAYSCALE)
        ground_truth = cv2.imread(str(groundTruthDir_fpath / imageName), cv2.IMREAD_GRAYSCALE)
        
        # Ensure that images are read correctly
        if detected is None or ground_truth is None:
            print(f"Warning: Could not read images {imageName}. Skipping.")
            continue
        
        # Convert images to binary (if necessary)
        _, detected_bin = cv2.threshold(detected, 127, 1, cv2.THRESH_BINARY)
        _, ground_truth_bin = cv2.threshold(ground_truth, 127, 1, cv2.THRESH_BINARY)
        
        intersection = np.logical_and(detected_bin, ground_truth_bin)
        union = np.logical_or(detected_bin, ground_truth_bin)
        
        if np.sum(union) == 0:
            print(f"Warning: Union of detected and ground truth is zero for {imageName}. Skipping.")
            continue
        
        iou = np.sum(intersection) / np.sum(union)
        
        if get_iou_list:
            IoU[imageName] = iou
        else:
            IoU.append(iou)
    
    if len(IoU) == 0:
        print("Warning: No valid IoU values computed. Returning zero.")
        return 0.0  # or handle this case as needed
    
    if get_iou_list:
        return IoU
    else:
        return np.mean(IoU)

def run_algorithm(cfg_fileName = 'BO.cfg'):
        command = ['python', 'main.py', cfg_fileName]
        subprocess.run(command)
        
@use_named_args(param_space)
def objective(**params):
    """
    Objective function for Bayesian Optimization.
    Evaluates the algorithm's performance on the annotated images.
    """
    
    createConfigFile(pths['prj_fpth'] / pths['cfg_rpth'], 
                     params)
    run_algorithm()
    
    trn_eval_fpth = pths['prj_fpth'] / pths['trn_rpth'] / trn_subD['eval']
    trn_gt_fpth = pths['prj_fpth'] / pths['trn_rpth'] / trn_subD['gt']
    
    lst_idx = updateTemplateIndex(trn_eval_fpth,
                                  pths['run_tmplt'],
                                  0)
    
    trn_lstRunD_fpth = trn_eval_fpth / pths['run_tmplt'].format(lst_idx)
    
    # Create Masks for the latest run
    generateMasks(trn_lstRunD_fpth / run_subD['img'],
                  trn_lstRunD_fpth / run_subD['mask'],
                  threshold_value = 10)
    
    score = compute_iou(trn_lstRunD_fpth / run_subD['mask'], 
                        trn_gt_fpth / run_subD['mask'])
    
    # remove the run directory (bug #5: os.system('rm -rf') is Unix-only and silently
    # fails on Windows, leaving stale version_N dirs that mis-index the next eval).
    shutil.rmtree(trn_lstRunD_fpth, ignore_errors=True)

    return -score

def generateMasks_inTrn_GT(base_trn_dir_fpath):
    
    gt_fpath = base_trn_dir_fpath / trn_subD['gt']
    
    generateMasks(gt_fpath / run_subD['img'],
                  gt_fpath / run_subD['mask'])

def generateMasks_inVal_GT_BO_manual( base_val_dir_fpath):
    
    gt_fpath    = base_val_dir_fpath / val_subD['gt']
    BO_fpath    = base_val_dir_fpath / val_subD['out_BO']
    man_fpath   = base_val_dir_fpath / val_subD['out_man']
    
    BO_lstRunDirIdx = updateTemplateIndex(BO_fpath,
                                          pths['run_tmplt'],
                                          0)
    
    man_lstRunDirIdx = updateTemplateIndex(man_fpath,
                                           pths['run_tmplt'],
                                           0)
    
    BO_runDir_fpath = BO_fpath / pths['run_tmplt'].format(BO_lstRunDirIdx)
    man_runDir_fpath = man_fpath / pths['run_tmplt'].format(man_lstRunDirIdx)
    
    generateMasks(gt_fpath / run_subD['img'],
                  gt_fpath / run_subD['mask'])
    
    
    generateMasks(BO_runDir_fpath / run_subD['img'],
                  BO_runDir_fpath / run_subD['mask'])
    
    generateMasks(man_runDir_fpath / run_subD['img'],
                  man_runDir_fpath / run_subD['mask'])

def write_iou_to_file(iou, 
                      fpath, 
                      grate_masks_dir_fpth, 
                      gt_masks_dir_fpth):
    with open (fpath, 'w') as f:
        f.write('IOU\n')
        f.write('Ground Truth Masks Directory   : ' + str(gt_masks_dir_fpth) + '\n')
        f.write('GRATE Masks Directory          : ' + str(grate_masks_dir_fpth) + '\n')
        
        for key, value in iou.items():
            f.write(key + ' : ' + str(value) + '\n')
        
        f.write('\n')
        f.write('Avg IOU: ' + str(np.mean(list(iou.values()))))
        f.write('\n')

def compute_ioU_and_write_to_file(base_dir_fpath):
  
    gt_fpath    = base_dir_fpath / val_subD['gt']
    BO_fpath    = base_dir_fpath / val_subD['out_BO']
    man_fpath   = base_dir_fpath / val_subD['out_man']
    
    BO_lstRunDirIdx = updateTemplateIndex(BO_fpath,
                                          pths['run_tmplt'],
                                          0)
    
    man_lstRunDirIdx = updateTemplateIndex(man_fpath,
                                           pths['run_tmplt'],
                                           0)

    BO_runDir_fpath     = BO_fpath / pths['run_tmplt'].format(BO_lstRunDirIdx)
    man_runDir_fpath    = man_fpath / pths['run_tmplt'].format(man_lstRunDirIdx)
    
    # calculate BO and manual IOU
    print('Calculating BO IOU...')
    BO_iou = compute_iou(BO_runDir_fpath / run_subD['mask'], 
                         gt_fpath / run_subD['mask'], 
                         get_iou_list=True)
    
    print('Calculating Manual IOU...')
    manual_iou = compute_iou(man_runDir_fpath / run_subD['mask'], 
                             gt_fpath / run_subD['mask'],
                             get_iou_list=True)
    
    # Write IOU to file
    write_iou_to_file(  BO_iou, 
                        BO_runDir_fpath / 'iou_log.txt', 
                        BO_runDir_fpath / run_subD['mask'],
                        gt_fpath / run_subD['mask'])
    write_iou_to_file(  manual_iou, 
                        man_runDir_fpath / 'iou_log.txt',
                        man_runDir_fpath / run_subD['mask'],
                        gt_fpath / run_subD['mask'])
    

def robust_save_checkpoint(checkpoint, filename):
    """
    Save a checkpoint object to a file robustly using atomic writes.
    
    Args:
        checkpoint: The data (e.g., an optimization result) to be saved.
        filename: The target filename for the checkpoint.
    """
    dir_name = os.path.dirname(filename)

    # Init before the try so the except handler can't NameError on it (bug #8).
    temp_name = None
    # Create a temporary file in the same directory
    try:
        with tempfile.NamedTemporaryFile(mode='wb', delete=False, dir=dir_name) as tf:
            pickle.dump(checkpoint, tf)
            temp_name = tf.name
        # Atomically move the temporary file to the target location
        os.replace(temp_name, filename)
        print(f"Checkpoint saved successfully to {filename}")
    except Exception as e:
        print(f"Failed to save checkpoint to {filename}: {e}")
        # Optionally, remove the temporary file if it exists
        if temp_name and os.path.exists(temp_name):
            os.remove(temp_name)

if __name__ == "__main__":
    
    # Assume n_calls is defined, for example:
    n_calls = 300
    n_initial_points = 10
    random_state = 42
    store_frequency = max(1, int(n_calls * 0.1))  # Saves every 10% of n_calls
    
    trn_eval_fpth = pths['prj_fpth'] / pths['trn_rpth'] / trn_subD['eval']
    # Prepare the ground truth masks for training
    generateMasks_inTrn_GT(pths['prj_fpth'] / pths['trn_rpth'])
    
    # CreateMaskFromAnnotatedImagesInsideDir(pathsDict['prj_fpth'] / pths['trn_rpth'] / trn_subD['gt'] / run_subD['img'], 
    # pathsDict['prj_fpth'] / pths['trn_rpth'] / trn_subD['gt'] / run_subD['mask'], 
    # threshold_value=10)
    
    checkDirStructure()
    
    # Path to the checkpoint file
    checkpoint_file_fpath = trn_eval_fpth / 'checkpoint.pkl'
    
    # Attempt to resume from checkpoint if it exists
    x0, y0 = None, None
    if checkpoint_file_fpath.exists():
        print("Checkpoint found. Attempting to resume optimization from checkpoint.")
        try:
            with open(checkpoint_file_fpath, 'rb') as f:
                previous_result = pickle.load(f)
            x0 = previous_result.x_iters
            y0 = previous_result.func_vals
            print("Checkpoint loaded successfully.")
        except Exception as e:
            print("Failed to load checkpoint due to error:", e)
            print("Starting new optimization and overwriting the checkpoint.")
            x0, y0 = None, None
    else:
        print("No checkpoint found. Starting a new optimization.")
    
    # Custom callback to save best parameters at each iteration
    best_score_so_far = float('inf')  # Smaller is better since objective returns -IoU
    
    def createModifiedConfigFile(configFilePath, configDict, trainingRun=True):
        """
        Makes a copy of configDict, sets debug=1 and bayesian_opt_run=False,
        then calls the original createConfigFile.
        """
        modified_config = configDict.copy()
        modified_config['debug'] = 1
        modified_config['bayesian_opt_run'] = False
        createConfigFile(configFilePath, modified_config, trainingRun)

    def best_params_callback(res):
        """
        This callback is invoked at the end of each iteration of gp_minimize.
        It does two things:
        1. Always writes the current best parameters to 'best_params.cfg' in trn_eval_fpth.
        2. If the newly found objective is strictly better, we:
            - Copy/write a new config file into pths['prj_fpth']/configFiles,
            - Immediately call run_algorithm() with that config file,
            - Print a message about the improvement.
        """
        global best_score_so_far
        
        # 1) Write the current best parameters for reference
        best_params_current = dict(zip((dim.name for dim in param_space), res.x))
        createConfigFile(trn_eval_fpth / 'best_params.cfg', best_params_current)
        
        iteration_num = len(res.x_iters)
        print(f"Iteration {iteration_num}: Current best parameters (from skopt): {best_params_current}")
        
        # 2) Check if the new objective is strictly better (remember objective is negative IoU)
        current_best_obj = res.fun
        if current_best_obj < best_score_so_far:
            # Update the global best score
            best_score_so_far = current_best_obj
            
            # Copy or directly write a new config file in configFiles
            new_cfg_filename = f"best_params_iter_{iteration_num}.cfg"
            new_cfg_fpath = pths['prj_fpth'] / 'configFiles' / new_cfg_filename
            
            # createConfigFile(new_cfg_fpath, best_params_current, trainingRun=True)
            createModifiedConfigFile(new_cfg_fpath, best_params_current, trainingRun=True)
            
            # Run the algorithm with these improved parameters
            run_algorithm(new_cfg_filename)
            
            print(
                f"\n[Improvement] Iteration {iteration_num}: "
                f"New best objective = {current_best_obj:.6f} "
                f"(remember: more negative => better IoU).\n"
                f"Saved config to: {new_cfg_fpath}\n"
                "Just ran the algorithm with these new parameters.\n"
            )
    
    def checkpoint_callback(res):
        """
        Saves a checkpoint to 'checkpoint.pkl' every N evaluations (store_frequency).
        """
        iteration = len(res.x_iters)
        if (iteration % store_frequency == 0) or (iteration == n_calls):
            robust_save_checkpoint(res, str(checkpoint_file_fpath))

    # Run Bayesian Optimization. If resuming, set n_initial_points=0.
    res = gp_minimize(
        func=objective,
        dimensions=param_space,
        acq_func='EI',      # Expected Improvement
        n_calls=n_calls,
        n_initial_points= n_initial_points if x0 is None else 0,
        random_state= random_state,
        callback=[checkpoint_callback, best_params_callback],
        x0=x0,
        y0=y0
    )

    # Print the best found parameters and the corresponding score
    print("Best parameters found:")
    for name, value in zip([dim.name for dim in param_space], res.x):
        print(f"{name}: {value}")

    print(f"Best objective value: {-res.fun}")
    
    # Store the results and convergence plot
    with open(trn_eval_fpth / 'results.txt', 'w') as f:
        f.write(f"Best parameters found:\n")
        f.write(f"Best objective value: {-res.fun}\n")
        best_eval = res.func_vals.argmin() + 1
        f.write(f"Best evaluation number: {best_eval}\n")
    
    with open(trn_eval_fpth / 'convergence.csv', 'w') as f:
        f.write(f"Evaluations, Objective Value, Min Objective Value\n")
        min_val = res.func_vals[0]
        for i, val in enumerate(res.func_vals):
            min_val = min(min_val, val)
            f.write(f"{i+1}, {val}, {min_val}\n")
            
    plot_convergence(res)
    plt.savefig(trn_eval_fpth / 'convergence_plot.png')
    
    # Save the best parameters to a config file
    best_params = dict(zip([dim.name for dim in param_space], res.x))
    createConfigFile(trn_eval_fpth / 'best_params.cfg', best_params)
    
    plot_evaluations(res)
    plt.savefig(trn_eval_fpth / 'evaluations_plot.png')
    
    plot_objective(res)
    plt.savefig(trn_eval_fpth / 'objective_plot.png')
    
    # Run the algorithm with the best parameters found for the validation set
    bestCfgFilePath = trn_eval_fpth / 'best_params.cfg'
    
    print(f"Running the algorithm with the best parameters found on the validation set using {bestCfgFilePath}")
    
    # Update the input and output directories in the config file
    cfgDict = libconf.load(open(bestCfgFilePath))
    
    createConfigFile( pths['prj_fpth'] / pths['cfg_rpth'], 
                     cfgDict, 
                     trainingRun=False)
    
    run_algorithm()
    
    # run the manual algorithm using manual.cfg
    run_algorithm('manual.cfg')
    
    # Create Masks for groundTruth, BO and manual in validation set
    generateMasks_inVal_GT_BO_manual( pths['prj_fpth'] / pths['val_rpth'])
    
    compute_ioU_and_write_to_file(pths['prj_fpth'] / pths['val_rpth'])