"""
This script is a clean sheet for this one
flow_matching/sandbox/DMRG/tt_recflow_param_sharing_arch_models_trainer_old.py
to make stuff more modular and testable

Reference Implementation of RecFlow (NN version)
https://colab.research.google.com/drive/1CyUP5xbA3pjH55HDWOA8vRgk2EEyEl_P?usp=sharing
https://github.com/gnobitab/RectifiedFlow#interactive-colab-notebooks (other versions for v impl.)

Sample runs
(cmd-args)
( 1 )
--data-snapshot-filepath
"data-snapshots/experimental/data_snapshot_gaussian_mixture_2d_ncomp_16_data_dim_2_n_train_test_eval_500000_500000_200000.pkl"
--vt-model
"nn"
--vt-opt
"adam"
--trajectory-model
"global"

Reference Impl for RecFlow
https://colab.research.google.com/drive/1CyUP5xbA3pjH55HDWOA8vRgk2EEyEl_P?usp=sharing

Fixed-teacher reflow (added 2026-12-13)
---------------------------------------
All code for this mode is marked with the tag [fixed-teacher] (grep for it to review).

Why
    The default reflow (--reflow-iterations N) is a *self*-reflow: the network trained on (prior, data)
    pairs generates its own couplings (z0, z1 = model(z0)) and then KEEPS training the same network
    (same weights, same optimizer) on them. The teacher and the student are therefore the same network.
    To study how much capacity a reflow model needs, the student width must change while the teacher
    (and so the couplings) stays fixed. With self-reflow, shrinking the width also shrinks the teacher,
    so a worse result could come from worse couplings rather than from a too-small student.

What it does
    1. Loads a trained 1-RecFlow artifact as a frozen teacher (--teacher-artifact-path).
       The teacher is models[-1] of that artifact. It must be a global NN with a Gaussian prior trained on
       the same --data-snapshot-filepath.
    2. Builds the couplings with the teacher: z0 ~ N(0, I), z1 = ODE-solve of the teacher from z0
       (--ode-solver-method, required), for as many train/test samples as the data snapshot has.
       These replace the usual (prior, data) training pairs. The data snapshot's x1 is not used for training.
    3. Trains a NEW, randomly initialised student (--nn-hidden-dim, --nn-depth) on these couplings, once
       (--reflow-iterations must be 0 or omitted; the student itself is not reflowed further).
    4. Optional cache (--reflow-couplings-file): the first run saves the couplings, later runs load them,
       so every student in a sweep trains on exactly the same couplings. The cache stores the teacher path,
       solver and sizes, and loading a cache made with different ones raises an error.

Saved artifact (same format as before, so inference_and_evaluation.py works unchanged)
    models     = [teacher, student]   -> inference uses models[-1], i.e. the student
    reflows    = teacher reflows + 1  -> 1 for a 1-RecFlow teacher, i.e. a 2-RecFlow student
    hyperparams = the STUDENT's hyperparams
    teacher    = {artifact_path, hyperparams, reflows, couplings_ode_solver_method, couplings_file}
    The file name gets "_student_reflows_<reflows>" after the hyperparams.

Example (2-RecFlow student of width 64 from a width-256 1-RecFlow teacher; one command, split here for reading)
    python -m ttflow.training.nn.vt_trainer
        --data-snapshot-filepath <same snapshot the teacher was trained on>
        --vt-model nn --vt-opt adam --trajectory-model global --prior gaussian
        --teacher-artifact-path <1-RecFlow width-256 artifact .pkl>
        --ode-solver-method dopri8
        --reflow-couplings-file <couplings cache .pkl>
        --nn-hidden-dim 64 --nn-depth 2

Without --teacher-artifact-path the trainer behaves exactly as before.

"""
import argparse
import math
import os
import pickle
from tqdm import tqdm
import numpy as np
import torch
from loguru import logger
from ttflow.data_generation.data_utils import DataUtils
from ttflow.training.nn.nn_models import VelocityFieldRegressionNet
from ttflow.training.nn.rectified_flows_utils import RectifiedFlowsUtils
from ttflow.training.nn.vt_trainer_utils import VTTrainerUtils
from ttflow.utils import check_system_memory_and_swap, get_inmemory_size_mb
from datetime import datetime

RUN_TIMESTAMP = datetime.now().isoformat()
#
LOGGER_DIR = "logs/training"

# Constants
MIN_MEM_GB = 30
MIN_SWAP_GB = 32
SEED = 42

# FILE PATHS
# param choices
VT_MODEL_CHOICES = ["nn", "tt"]
VT_OPT_CHOICES = ["adam",  # nn
                  "als", "dmrg-truncation", "dmrg-entropy"  # tt
                  ]
TRAJECTORY_MODELING_CHOICES = ["global", "piecewise"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run with a data snapshot.")
    parser.add_argument(
        "--data-snapshot-filepath",
        type=str,
        help="Path to the .pkl data snapshot file.",
    )
    parser.add_argument(
        "--use-gpu",
        default=True,
        action="store_true",
        help="Use the GPU if available (default: CPU).",
    )
    # rectified flow modeling parameters
    parser.add_argument("--vt-model", type=str, choices=VT_MODEL_CHOICES,
                        help="modeling vt either nn or tt", required=True)
    parser.add_argument("--vt-opt", type=str, choices=VT_OPT_CHOICES,
                        help="opt for vt model", required=True)
    parser.add_argument("--trajectory-model", type=str, choices=TRAJECTORY_MODELING_CHOICES,
                        help="either modeling the global trajectory or on piecewise basis ", required=True)
    parser.add_argument("--ode-solver-method", type=str, choices=["rk4", "euler", "dopri8"],
                        help="odesolve method", required=False)
    parser.add_argument("--rectification-linearity", type=str, choices=["linear", "nonlinear"],
                        default="linear", help="Is the rectification process linear or non-linear")
    # [fixed-teacher] default changed from 1 to None so that we can tell "not given" from "given".
    # None still becomes 1 when no teacher is used (see the start of __main__), so old commands behave the same.
    parser.add_argument("--reflow-iterations", type=int, default=None,
                        help="Number of reflows (default 1). Must be 0 or omitted with --teacher-artifact-path.")
    # [fixed-teacher] train a fresh student on couplings generated by a pretrained, frozen teacher
    # (see "Fixed-teacher reflow" in the module docstring)
    parser.add_argument("--teacher-artifact-path", type=str, default=None,
                        help="Path to a trained vt artifact (.pkl) used as a fixed teacher. The teacher generates "
                             "the reflow couplings (z0, z1) and a NEW student (--nn-hidden-dim, --nn-depth) is "
                             "trained on them once. Requires --ode-solver-method.")
    parser.add_argument("--reflow-couplings-file", type=str, default=None,
                        help="Optional .pkl cache for the teacher couplings. If it exists it is loaded (and checked "
                             "against the teacher and solver), otherwise the couplings are generated and saved "
                             "there, so every student trains on exactly the same couplings.")
    # NN arch and train params
    # same arch and opt hyperparams in
    #   https://colab.research.google.com/drive/1CyUP5xbA3pjH55HDWOA8vRgk2EEyEl_P?usp=sharing

    # trajectory params
    # see https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html#nonlinear-rectified-flows

    parser.add_argument(
        "--nn-epochs",
        type=int,
        default=200,  # for range starting form zero
        help="number of epochs",
    )
    parser.add_argument(
        "--nn-hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension size of the neural network (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Batch size for training (default: 2048)",
    )
    parser.add_argument(
        "--nn-depth",
        type=int,
        default=2,
        help="Number of layers in the neural network (default: 2)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for the optimizer (default: 0.001)",
    )
    parser.add_argument(
        "--nn-reg-lambda",
        type=float,
        default=1e-3,
        help="L2 regularization weight lambda (default: 0.001)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Patience steps for early stopping (default: 10)",
    )
    parser.add_argument(
        "--min-rel-loss-delta",
        type=float,
        default=5e-5,
        help="Minimum relative loss reduction required to count as an improvement (default: 5e-05)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",  # defaults to False; becomes True when the flag is passed
        help="Show what would happen without making changes",
    )
    # prior
    parser.add_argument(
        "--prior",
        type=str,  # defaults to False; becomes True when the flag is passed
        choices=["gaussian", "uniform"],
        help="prior dist",
    )
    # dirs
    parser.add_argument("--logs-dir", type=str, help="Path to the logs directory", default="logs")
    parser.add_argument("--output-model-dir", default="models/experimental", required=False)
    return parser.parse_args()


def load_teacher(teacher_artifact_path, data_snapshot_filepath, device):
    """[fixed-teacher] Load a trained vt artifact and return its last model as a frozen teacher.

    Checks (fail early instead of training on wrong couplings):
      * the artifact is a global-trajectory NN (the only kind this trainer produces),
      * its prior is Gaussian (generate_reflow_data always samples z0 from N(0, I)),
      * it was trained on the same data snapshot as this run (compared as absolute paths).

    The teacher is moved to `device`, put in eval mode and its parameters get requires_grad=False,
    so it cannot be changed by accident.

    Returns:
        (teacher_artifact, teacher_model): the full artifact dict (for its metadata) and models[-1].
    """
    with open(teacher_artifact_path, "rb") as f:
        teacher_artifact = pickle.load(f)
    assert teacher_artifact.get("arch") == "nn" and teacher_artifact.get("trajectory_model") == "global", \
        "teacher must be a global-trajectory NN artifact"
    assert teacher_artifact.get("prior") == "gaussian", \
        "teacher couplings are generated from a Gaussian prior, so the teacher must use a Gaussian prior"
    if os.path.abspath(teacher_artifact["data_snapshot_filepath"]) != os.path.abspath(data_snapshot_filepath):
        raise ValueError(f"teacher was trained on {teacher_artifact['data_snapshot_filepath']}, "
                         f"but --data-snapshot-filepath is {data_snapshot_filepath}")
    teacher_model = teacher_artifact["models"][-1].to(device)
    # VelocityFieldRegressionNet stores its device as an attribute; keep it in sync with .to(device)
    teacher_model.device = torch.device(device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    return teacher_artifact, teacher_model


def load_or_generate_teacher_couplings(teacher_model, teacher_artifact_path, n_train, n_test, dim, t_eval,
                                       data_type, device, ode_solver_method, couplings_file=None):
    """[fixed-teacher] Return the teacher couplings (z0_train, z1_train, z0_test, z1_test).

    z0 ~ N(0, I) and z1 is the end point of the teacher's ODE from z0, solved with `ode_solver_method`
    (the same generate_reflow_data used by the self-reflow loop). Train and test couplings are generated
    separately, with n_train and n_test samples (the sizes of the data snapshot's splits).

    couplings_file (optional cache):
      * file exists  -> load it; its key (teacher path, solver, n_train, n_test, dim) must match this run,
                        otherwise ValueError (protects against silently reusing couplings from another teacher)
      * file missing -> generate the couplings and save them there (tensors stored on CPU)
      * None         -> generate the couplings every run, no caching
    Note: the cache key uses the teacher's path, not its contents. Do not overwrite a teacher .pkl in place.
    """
    # identifies which teacher/solver/sizes produced a cached couplings file
    key = {"teacher_artifact_path": os.path.abspath(teacher_artifact_path),
           "ode_solver_method": ode_solver_method, "n_train": n_train, "n_test": n_test, "dim": dim}
    if couplings_file is not None and os.path.exists(couplings_file):
        logger.info(f"Loading teacher couplings from {couplings_file}")
        with open(couplings_file, "rb") as f:
            cached = pickle.load(f)
        if cached["key"] != key:
            raise ValueError(f"couplings file {couplings_file} was made with {cached['key']}, expected {key}")
        return tuple(cached[k].to(dtype=data_type, device=device)
                     for k in ("z0_train", "z1_train", "z0_test", "z1_test"))
    inference_batch_size = 1024 * 4  # same value as the self-reflow loop below
    couplings = {}
    for split, n in (("train", n_train), ("test", n_test)):
        logger.info(f"Generating teacher couplings for {split} (n = {n}, solver = {ode_solver_method})")
        z0, z1 = RectifiedFlowsUtils.generate_reflow_data(n=n, dim=dim, t_eval=t_eval, vt_model=teacher_model,
                                                          data_type=data_type, device=device,
                                                          inference_batch_size=inference_batch_size,
                                                          ode_solver_method=ode_solver_method)
        couplings[f"z0_{split}"], couplings[f"z1_{split}"] = z0, z1
    if couplings_file is not None:
        os.makedirs(os.path.dirname(couplings_file) or ".", exist_ok=True)
        with open(couplings_file, "wb") as f:
            pickle.dump({"key": key, **{k: v.cpu() for k, v in couplings.items()}}, f)
        logger.info(f"Teacher couplings saved to {couplings_file}")
    return couplings["z0_train"], couplings["z1_train"], couplings["z0_test"], couplings["z1_test"]


if __name__ == "__main__":

    # pars args
    args = parse_args()
    # [fixed-teacher] validate the mode and resolve --reflow-iterations:
    #   with a teacher    -> the loop below runs once (reflow_iterations = 0): one training of the student
    #   without a teacher -> None means the old default of 1 reflow
    use_teacher = args.teacher_artifact_path is not None
    if use_teacher:
        if args.reflow_iterations not in (None, 0):
            raise ValueError("with --teacher-artifact-path the student is trained once on the teacher couplings; "
                             "--reflow-iterations must be 0 or omitted")
        if args.ode_solver_method is None:
            raise ValueError("--teacher-artifact-path requires --ode-solver-method (used to generate the couplings)")
        args.reflow_iterations = 0  # no further reflows of the student itself
    elif args.reflow_iterations is None:
        args.reflow_iterations = 1  # previous default
    logger.info(f"args = {args}")
    # logger file
    log_file_path = os.path.join(LOGGER_DIR, f"vt_trainer_"
                                             f"{args.vt_model}_"
                                             f"{args.vt_opt}_"
                                             f"{args.trajectory_model}_"
                                             f"{RUN_TIMESTAMP}.log")
    # logging metadata , dependent on args
    # logging
    experiment_timestamp = datetime.now().isoformat()

    # set nn_epochs
    nn_epochs = 1 if args.dry_run else args.nn_epochs
    # prior
    prior = args.prior

    # device and dtype
    data_type = torch.float32
    assert data_type == torch.float32
    is_available = torch.cuda.is_available()
    logger.info(f"is GPU/CUDA available = {is_available}")
    # set device
    device = torch.device("cuda" if is_available and args.use_gpu else "cpu")
    logger.info(f"device = {device}")
    # inference for reflow
    t_eval = torch.linspace(0, 1, 1000).to(dtype=data_type, device=device)
    # load file
    data_snapshot_filepath = args.data_snapshot_filepath
    logger.info(f"Using data snapshot: {data_snapshot_filepath}")
    # check params
    assert hasattr(args,
                   "data_snapshot_filepath") and args.data_snapshot_filepath is not None, "data_snapshot_filepath is None"
    assert hasattr(args, "trajectory_model") and args.trajectory_model is not None, f"args.trajectory_model is None"
    # checking memory
    assert check_system_memory_and_swap(min_ram_gb=MIN_MEM_GB, min_swap_gb=MIN_SWAP_GB), "low memory, increase! "
    # loads data
    with open(data_snapshot_filepath, "rb") as f:
        data_snapshot = pickle.load(f)
    # data metadata
    dataset_name = data_snapshot["dataset_name"]
    # log path

    logger.add(
        log_file_path,
        rotation="10 MB",  # Rotate when file size reaches 10MB (or "1 day", "00:00", etc.)
        retention="10 days",  # Keep old log files for 10 days before deleting
        compression="zip",  # Compress rotated files into .zip
        level="DEBUG",  # Minimum severity level to log to this file
        enqueue=True,  # Thread/process-safe logging
        encoding="utf-8",
    )
    # monitoring data size
    data_pkl_mem_size_mb = get_inmemory_size_mb(obj=data_snapshot)
    logger.info(f"data pkl size = {np.round(data_pkl_mem_size_mb / 1000.0, 2)} GB")
    # data params text  - to be used in output file name
    data_params = "_".join(f"{k}_{v}" for k, v in data_snapshot["params"].items())
    # load x0,x1 for train/test splits (no eval , yet)
    z1_train = data_snapshot["train"]["x1"].to(dtype=data_type, device=device)
    z1_test = data_snapshot["test"]["x1"].to(dtype=data_type, device=device)
    # generate prior
    if args.prior == "gaussian":
        z0_train = DataUtils.generate_gaussian_prior(dim=z1_train.shape[1], n_samples=z1_train.shape[0])
        z0_test = DataUtils.generate_gaussian_prior(dim=z1_test.shape[1], n_samples=z1_test.shape[0])
    elif args.prior == "uniform":
        z0_train = DataUtils.generate_uniform_prior(dim=z1_train.shape[1], n_samples=z1_train.shape[0])
        z0_test = DataUtils.generate_uniform_prior(dim=z1_test.shape[1], n_samples=z1_test.shape[0])
    else:
        raise ValueError(f"Unknown prior {args.prior}")
    z0_train = z0_train.to(dtype=data_type, device=device)
    z0_test = z0_test.to(dtype=data_type, device=device)
    # [fixed-teacher] replace the (prior, data) training pairs built above with the teacher's couplings
    # (z0, teacher(z0)). Everything after this point (epochs, the training loop) is unchanged and simply
    # trains the new network on these pairs.
    teacher_artifact, teacher_model = None, None
    if use_teacher:
        assert args.prior == "gaussian", "--teacher-artifact-path requires --prior gaussian"
        teacher_artifact, teacher_model = load_teacher(args.teacher_artifact_path, data_snapshot_filepath, device)
        logger.info(f"Teacher loaded from {args.teacher_artifact_path} "
                    f"(hyperparams = {teacher_artifact['hyperparams']}, reflows = {teacher_artifact['reflows']})")
        z0_train, z1_train, z0_test, z1_test = load_or_generate_teacher_couplings(
            teacher_model=teacher_model, teacher_artifact_path=args.teacher_artifact_path,
            n_train=z1_train.shape[0], n_test=z1_test.shape[0], dim=z1_train.shape[1], t_eval=t_eval,
            data_type=data_type, device=device, ode_solver_method=args.ode_solver_method,
            couplings_file=args.reflow_couplings_file)
    # (dynamically) determine epochs - fixing the number of param updates and determine nn_epochs based on it
    n_train = z1_train.shape[0]
    num_batches_per_epoch = math.ceil(float(n_train) / args.batch_size)
    if args.trajectory_model == "global":
        # generate xt (train,test)
        logger.info(f"Generating training data for the global trajectory training process..")
        if args.vt_model == "nn":
            # create RegNet
            if args.vt_opt == "adam":

                nn_models = []  # TODO - for tracking only, always use the last model in global reflow
                learning_curves = []  # for each reflowed model
                # train on z0,z1 (train and test)
                nn_model = VelocityFieldRegressionNet(
                    input_dim=z0_train.shape[1] + 1,
                    hidden_dim=args.nn_hidden_dim,
                    output_dim=z0_train.shape[1],
                    depth=args.nn_depth,
                    device=device,
                    data_type=data_type,
                )

                nn_optimizer = torch.optim.Adam(
                    nn_model.parameters(), lr=args.lr, weight_decay=args.nn_reg_lambda
                )
                logger.info(
                    "***********************************************************\n"
                    "Training Model Specs:\n"
                    f"  [Model Architecture]\n"
                    f"    - model =                   {nn_model}\n"
                    f"    - Input Dim:                {z0_train.shape[1] + 1}\n"
                    f"    - Hidden Dim:               {args.nn_hidden_dim}\n"
                    f"    - Output Dim:               {z0_train.shape[1]}\n"
                    f"    - Depth:                    {args.nn_depth}\n"
                    f"    - Device:                   {device}\n"
                    f"    - Data Type:                {data_type}\n"
                    f"  [Optimizer Specs]\n"
                    f"    - Optimizer :               {nn_optimizer}:\n"
                    f"    - Learning Rate:            {args.lr}\n"
                    f"    - Weight Decay (lambda):    {args.nn_reg_lambda}\n"
                    f"  [Training Params]\n"
                    f"    - Epochs:                   {nn_epochs}\n"
                    f"    - Batch Size:               {args.batch_size}\n"
                    f"    - Patience:                 {args.patience}\n"
                    f"    - Min Rel Loss Delta:       {args.min_rel_loss_delta}\n"
                    f"    - ZT Mode:                  {args.rectification_linearity}\n"
                    f"    - Reflow Iterations:        {args.reflow_iterations}\n"
                    "**********************************************************"
                )
                for reflow_iteration in tqdm(range(args.reflow_iterations + 1), desc="reflow iterations"):
                    logger.info("Reflow iteration: {}".format(reflow_iteration))
                    learning_curve = VTTrainerUtils.reflow_nn_train(model=nn_model, optimizer=nn_optimizer,
                                                                    z0_train=z0_train, z1_train=z1_train,
                                                                    z0_test=z0_test, z1_test=z1_test,
                                                                    batch_size=args.batch_size,
                                                                    epochs=nn_epochs, patience=args.patience,
                                                                    min_rel_loss_delta=args.min_rel_loss_delta,
                                                                    zt_mode=args.rectification_linearity)
                    # bug fix (2026-12-13): learning curves were computed but never stored, so every saved
                    # artifact had learning_curves = []. Applies to both modes.
                    learning_curves.append(learning_curve)
                    zt_test, t_test, y_test = DataUtils.get_rectified_flow_get_l2_data(z0=z0_test, z1=z1_test,
                                                                                       zt_mode=args.rectification_linearity)
                    zt_test_aug = torch.cat([zt_test, t_test], dim=1)
                    with torch.no_grad():
                        nn_model.eval()
                        y_pred = nn_model(zt_test_aug)
                        nn_models.append(nn_model)
                    if reflow_iteration == args.reflow_iterations:
                        logger.info(f"Given num_reflow_iterations = {args.reflow_iterations} "
                                    f"and current reflow_iteration = {reflow_iteration}, "
                                    f"no further reflows are needed, exiting the reflow loop")
                        break
                    # reflow part
                    # z0_train,z0_test (new reflow iteration)
                    inference_batch_size = 1024 * 4
                    logger.info(f"Reflow iteration # {reflow_iteration} : "
                                f"Generating z0_train,z1_train for reflow iteration # {reflow_iteration + 1}")
                    z0_train, z1_train = RectifiedFlowsUtils.generate_reflow_data(n=z0_train.shape[0],
                                                                                  dim=z0_train.shape[1],
                                                                                  t_eval=t_eval,
                                                                                  vt_model=nn_model,
                                                                                  data_type=data_type,
                                                                                  device=device,
                                                                                  inference_batch_size=inference_batch_size,
                                                                                  ode_solver_method=args.ode_solver_method)
                    # z0_test,z1_test (new reflow iteration)
                    logger.info(
                        f"Reflow iteration # {reflow_iteration + 1} : "
                        f"Generating z0_test,z1_test for reflow_iteration # {reflow_iteration + 2}")
                    z0_test, z1_test = RectifiedFlowsUtils.generate_reflow_data(n=z0_test.shape[0],
                                                                                dim=z0_test.shape[1],
                                                                                t_eval=t_eval,
                                                                                vt_model=nn_model,
                                                                                data_type=data_type,
                                                                                device=device,
                                                                                inference_batch_size=inference_batch_size,
                                                                                ode_solver_method=args.ode_solver_method)
                vt_artifact = {"models": nn_models, "reflows": args.reflow_iterations, "prior": prior,
                               "hyperparams": {"hidden_dim": args.nn_hidden_dim, "depth": args.nn_depth,
                                               "lr": args.lr,
                                               "batch_size": args.batch_size, "epochs": args.nn_epochs},
                               "data_snapshot_filepath": data_snapshot_filepath,
                               "trajectory_model": args.trajectory_model, "learning_curves": learning_curves,
                               "arch": "nn", "opt": args.vt_opt}
                model_hyperparams_text = "_".join(["hidden_dim", str(args.nn_hidden_dim), "depth", str(args.nn_depth)])
                if use_teacher:
                    # [fixed-teacher] artifact layout (see module docstring):
                    #   models  = [teacher, student]; inference_and_evaluation.py uses models[-1] = the student
                    #   reflows = teacher reflows + 1, so a student of a 1-RecFlow teacher is logged as 2-RecFlow
                    #   hyperparams (set above) describe the student; the teacher's are under "teacher"
                    vt_artifact["models"] = [teacher_model] + nn_models
                    vt_artifact["reflows"] = teacher_artifact["reflows"] + 1
                    vt_artifact["teacher"] = {"artifact_path": args.teacher_artifact_path,
                                              "hyperparams": teacher_artifact["hyperparams"],
                                              "reflows": teacher_artifact["reflows"],
                                              "couplings_ode_solver_method": args.ode_solver_method,
                                              "couplings_file": args.reflow_couplings_file}
                    model_hyperparams_text += f"_student_reflows_{vt_artifact['reflows']}"

            else:
                raise ValueError(f"vt_opt = {args.vt_opt} not supported.")
        else:
            raise NotImplementedError()
    else:
        raise NotImplementedError()
    output_model_filename = (f"vt_"
                             f"dataset_{dataset_name}_"
                             f"data_params_{data_params}_"
                             f"trajectory_model_{args.trajectory_model}_"
                             f"func_model_{args.vt_model}_"
                             f"model_hyperparams_{model_hyperparams_text}_"
                             f"opt_{args.vt_opt}_"
                             f""
                             f"nn_hidden_dim_{args.nn_hidden_dim}_timestamp_{experiment_timestamp}.pkl")
    output_model_artifact_path = os.path.join(args.output_model_dir, output_model_filename)
    with open(output_model_artifact_path, "wb") as f:
        pickle.dump(vt_artifact, f)
        f.flush()
        f.close()
    logger.info(f"Output model artifact saved to = {output_model_artifact_path}")
    logger.info(f"vt training process finished successfully.")
