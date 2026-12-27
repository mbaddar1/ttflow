import argparse
import os.path
import pickle
from typing import Tuple, Optional, Iterable, List, Union

import sys

import pykeops
from loguru import logger
import torch.nn
from torchdiffeq import odeint
from datetime import datetime
from geomloss import SamplesLoss

from ttflow.data_generation.data_utils import DataUtils
from ttflow.training.nn.nn_models import VelocityFieldRegressionNet
from ttflow.viz.viz import Visualizer
from tqdm import tqdm

INFERENCE_FIGURES_DIR = "figures/inference/experimental"
INFERENCE_LOGS_DIR = "logs/inference"
TRAJECTORY_FIGUERES_DIR = "figures/trajectories"


class InferenceHandler:
    INFERENCE_MODES = ["one-trajectory", "reflow", "piecewise"]

    def __init__(self, models: Union[List[torch.nn.Module] | torch.nn.Module],
                 inference_mode: str):
        self.x_shape = None
        self.pbar = None
        self.last_t = None
        if isinstance(models, torch.nn.Module):
            self.model = models
        elif isinstance(models, list) and all(isinstance(model, torch.nn.Module) for model in models):
            self.models = models
        else:
            raise ValueError(f"Invalid models parameters")

        self.inference_mode = inference_mode
        assert inference_mode in InferenceHandler.INFERENCE_MODES, "Inference mode must be one of {}".format(
            InferenceHandler.INFERENCE_MODES)
        if inference_mode == "one-trajectory":
            assert isinstance(models, torch.nn.Module)
        else:
            raise NotImplementedError(f"{self.inference_mode} not implemented yet!")

    # fixed-step solvers: they step exactly on the t grid (len(t_eval) - 1 steps)
    FIXED_GRID_METHODS = ("euler", "midpoint", "rk4", "explicit_adams", "implicit_adams")

    @torch.no_grad()
    def infer(self, x0: torch.Tensor, t_eval: torch.Tensor,
              rtol: float = 1e-7,
              atol: float = 1e-9, ode_solver_method: Optional[str] = None,
              endpoint_only: bool = False) -> Iterable[torch.Tensor]:
        """Solve the ODE from x0 over t_eval.

        endpoint_only=False (default): returns the solution at every point of t_eval, shape [len(t_eval), N*D].
        endpoint_only=True: returns only the solution at t_eval[0] and t_eval[-1], shape [2, N*D], so memory does
            not grow with len(t_eval). The numerical result is the same: a fixed-step solver still steps on the
            full t_eval grid (passed as its grid_constructor), and an adaptive solver (e.g. dopri8) chooses its
            own steps either way.
        """
        # TODO handle global and piecewise linear trajectory
        self.x_shape = x0.shape  # FIXME a work around
        self.pbar = tqdm(total=t_eval[-1].item() - t_eval[0].item(), desc=f"Solving ODE | Method = {ode_solver_method}")
        self.last_t = t_eval[0]
        if self.inference_mode == "one-trajectory":
            x0_flat = x0.ravel()
            t_out, options = t_eval, None
            if endpoint_only:
                t_out = t_eval[[0, -1]]
                if ode_solver_method in InferenceHandler.FIXED_GRID_METHODS:
                    options = {"grid_constructor": lambda func, y0, t: t_eval}
            traj = odeint(func=self.__fnn, y0=x0_flat, t=t_out, method=ode_solver_method, rtol=rtol, atol=atol,
                          options=options)
            return traj
        else:
            raise NotImplementedError(f"{self.inference_mode} not implemented yet!")

    def __fnn(self, t: float, x: torch.Tensor) -> float:
        assert self.x_shape is not None
        assert self.pbar is not None
        assert self.last_t is not None
        if self.inference_mode == "one-trajectory":
            x_reshaped = x.reshape(self.x_shape)
            t_tensor = torch.ones(self.x_shape[0], 1).type(x.dtype).to(x.device) * t
            x_aug = torch.cat([x_reshaped, t_tensor], dim=1)
            output = self.model(x_aug)
            # update pbar
            dt = (t - self.last_t).item()
            if dt > 0:
                self.pbar.update(dt)
                self.last_t = t
            return output.ravel()
        else:
            raise NotImplementedError(f"{self.inference_mode} not implemented yet!")

    @staticmethod
    def reshape_trajectory(trajectory: Iterable[torch.Tensor], tensor_shape: torch.Size):
        trajectory_list = [tensor.reshape(tensor_shape) for tensor in trajectory]
        return trajectory_list


class TransportEvaluator:
    @staticmethod
    def evaluate_sinkhorn_by_blur(
            x,
            y,
            blurs=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0),
            n_repeats=5,
            sample_size=10_000,
            scaling=0.99,
            seed=42,
    ):
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError("X and Y must have shape [N, D] with matching D.")
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("X and Y must contain only finite values.")
        if not 2 <= sample_size <= min(len(x), len(y)):
            raise ValueError("Invalid sample_size.")
        if n_repeats < 2:
            raise ValueError("n_repeats must be at least 2.")

        # Estimate characteristic data scale from real samples.
        x_scale = x[:min(len(x), 5000)]
        with torch.no_grad():
            distances = torch.cdist(x_scale, x_scale)
            distances.fill_diagonal_(float("inf"))
            typical_distance = distances.min(dim=1).values.median().item()

        # Add data-scale-aware blur candidates.
        blurs = sorted(set(blurs) | {
            typical_distance * multiplier
            for multiplier in (0.1, 0.25, 0.5, 1.0, 2.0)
        })
        blurs = [b for b in blurs if b > 1e-4]  # filter small values for numerical stability
        generator = torch.Generator(device="cpu").manual_seed(seed)
        results = {}

        for blur in tqdm(blurs, desc="sinkhorn-blurs"):
            values = {
                "real_generated": [],
                "real_real": [],
                "generated_generated": [],
            }

            loss_fn = SamplesLoss(
                loss="sinkhorn",
                p=2,
                blur=float(blur),
                debias=True,
                scaling=scaling,
                backend="online",
            )

            for _ in tqdm(range(n_repeats), desc="sinkhorn-repeats"):
                idx_x1 = torch.randperm(len(x), generator=generator)[:sample_size]
                idx_x2 = torch.randperm(len(x), generator=generator)[:sample_size]
                idx_y1 = torch.randperm(len(y), generator=generator)[:sample_size]
                idx_y2 = torch.randperm(len(y), generator=generator)[:sample_size]

                X1 = x[idx_x1.to(x.device)]
                X2 = x[idx_x2.to(x.device)]
                Y1 = y[idx_y1.to(y.device)]
                Y2 = y[idx_y2.to(y.device)]

                with torch.no_grad():
                    rg = loss_fn(X1, Y1).item()
                    rr = loss_fn(X1, X2).item()
                    gg = loss_fn(Y1, Y2).item()

                for name, value in (
                        ("real_generated", rg),
                        ("real_real", rr),
                        ("generated_generated", gg),
                ):
                    if not torch.isfinite(torch.tensor(value)):
                        raise RuntimeError(
                            f"Non-finite {name} loss for blur={blur}"
                        )
                    values[name].append(value)

            results[blur] = {
                name: {
                    "mean": float(torch.tensor(v, dtype=torch.float64).mean()),
                    "stddev": float(
                        torch.tensor(v, dtype=torch.float64).std(correction=1)
                    ),
                }
                for name, v in values.items()
            }

        return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference or processing with VT artifact"
    )
    parser.add_argument(
        "--vt-artifact-file-path",
        type=str,
        help="Path to the VT artifact pickle file.",
        required=True
    )
    parser.add_argument(
        "--n-inference",
        type=int,
        help="Number of samples to use in the inference process",
        required=False
    )
    parser.add_argument(
        "--n-time-points",
        type=int,
        default=1000,
        help="Number time points for ODESOLVE (inference/generation process)",
        required=False
    )
    parser.add_argument(
        "--ode-solver-method",
        type=str,
        choices=["rk4", "euler", "dopri8"],  # FIXME add more
        default="rk4",
        help="ODESOLVE method for inference",
        required=False
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip the trajectory plot and the inference figure (only inference + Sinkhorn evaluation). "
             "Also keeps only the ODE end point, so memory does not grow with --n-time-points. "
             "Avoids the occasional deadlock while saving the inference figure.",
    )
    return parser.parse_args()


TIMESTAMP = datetime.now().isoformat()
if __name__ == "__main__":
    # TODO Split inference / eval / viz to separate pipelines
    # load data snapshot and velocity model
    # do inference
    # plot inferred vs reference samples
    # calculate sink-horn score
    args = parse_args()
    logger.info(f"Parsed args = {args}")
    # check if torch can see gpu or not
    logger.info(f"Is cuda available for pytorch ? {torch.cuda.is_available()}")
    # check if cuda and gpu accessible by keops
    logger.info(f"KeOps GPU available ? {pykeops.config.gpu_available}")
    # set inference params

    # set filepaths
    vt_artifact_file_path = args.vt_artifact_file_path
    # load
    logger.info("Loading vt_artifact from {}".format(vt_artifact_file_path))
    with open(vt_artifact_file_path, "rb") as f:
        vt_artifact = pickle.load(f)
    assert isinstance(vt_artifact, dict)
    logger.info(f"loaded vt artifact(dict) : \n {vt_artifact}")
    logger.info(f"vt_model = \n{vt_artifact["models"][0]}")
    if len(vt_artifact["models"]) >= 1 and isinstance(vt_artifact["models"][0], VelocityFieldRegressionNet):
        model_arch_name = str(VelocityFieldRegressionNet.__name__)
    else:
        raise ValueError("Unknown model type for vt")
    logger.info(f"num_reflows = {vt_artifact['reflows']}")
    data_snapshot_file_path = vt_artifact["data_snapshot_filepath"]
    logger.info("Loading data_snapshot from {}".format(data_snapshot_file_path))
    with open(data_snapshot_file_path, "rb") as f:
        data_snapshot = pickle.load(f)
    logger.info(f"Successfully loaded data_snapshot from {data_snapshot_file_path}")
    assert isinstance(data_snapshot, dict)
    dataset_name = data_snapshot["dataset_name"]
    data_params = data_snapshot["params"]
    data_params_flat = "_".join(f"{k}_{v}" for k, v in data_params.items())
    # assertions
    assert isinstance(data_snapshot, dict)
    assert isinstance(vt_artifact, dict)
    logger.info("Successfully loaded vt_artifact and the linked data snapshot")
    # set inference hyperparams
    traj_model = vt_artifact["trajectory_model"]
    # mind the underscore in param name
    has_ode_solver_method_param = hasattr(args, "ode_solver_method") and args.ode_solver_method is not None
    if not has_ode_solver_method_param:
        raise ValueError("Must have ode-solver-method-param")
    ode_solver_method = args.ode_solver_method
    logger.info(f"traj_model = {traj_model}, ode_method = {ode_solver_method}")
    num_reflows = vt_artifact["reflows"]
    # do inference
    x1 = data_snapshot["eval"]["x1"]
    if vt_artifact["prior"] == "gaussian":
        x0 = DataUtils.generate_gaussian_prior(n_samples=x1.shape[0], dim=x1.shape[1])
    elif vt_artifact["prior"] == "uniform":
        x0 = DataUtils.generate_uniform_prior(n_samples=x1.shape[0], dim=x1.shape[1])
    else:
        raise ValueError(f"Unknown prior : {vt_artifact['prior']}")
    logger.info(f"x0.shape = {x0.shape}, x1.shape = {x1.shape}")
    if hasattr(args, "n_inference") and isinstance(args.n_inference, int):
        logger.info(f"Passed args.n_inference = {args.n_inference}, using it...")
        n_inference = args.n_inference
        x0 = x0[:n_inference, :]
        x1 = x1[:n_inference, :]
    else:
        logger.info(f"A valid n_inference is not passed, using all x0 samples, x0.shape = {x0.shape}")
    if vt_artifact["trajectory_model"] == "global":
        vt_nn_model = vt_artifact["models"][
            -1]  # get the latest model, I keep all reflow model just for possible debugging purposes
        assert isinstance(vt_nn_model, torch.nn.Module)
        param = next(vt_nn_model.parameters())
        model_device = param.device
        model_dtype = param.dtype
        x0 = x0.to(dtype=model_dtype, device=model_device)
        x1 = x1.to(dtype=model_dtype, device=model_device)
        inference_handler = InferenceHandler(models=vt_nn_model, inference_mode="one-trajectory")
        t_eval = torch.linspace(start=0, end=1, steps=args.n_time_points).to(dtype=model_dtype, device=model_device)
        logger.info(
            f"*** Starting inference x0->x1_hat over t_eval : x0.shape = {x0.shape} | "
            f"len(t_eval) = {len(t_eval)} | "
            f"ode_solve_method = {args.ode_solver_method}***")
        start_time = datetime.now()
        traj = inference_handler.infer(x0=x0, t_eval=t_eval, ode_solver_method=ode_solver_method,
                                       endpoint_only=args.skip_figures)
        end_time = datetime.now()
        inference_time_seconds = (end_time - start_time).total_seconds()
    else:
        raise NotImplementedError("This inference case is not implemented")
    ################################
    #### Trajectory plotting #######
    ################################
    # Viz the trajectory (sample of it); skipped with --skip-figures (traj then holds only the end points)
    if not args.skip_figures:
        trajectory_plotting_sample_size = 100
        trajectory_reshaped = InferenceHandler.reshape_trajectory(trajectory=traj, tensor_shape=x0.shape)
        sample_trajectory = Visualizer.sample_trajectory(trajectory=trajectory_reshaped,
                                                         sample_size=trajectory_plotting_sample_size)
        data_params_text = ", ".join(f"{k}={v}" for k, v in data_params.items())
        trajectory_output_filename = (f"trajectory_{dataset_name}_{model_arch_name}_"
                                      f"num_reflows_{num_reflows}_{data_params_text}_{ode_solver_method}_"
                                      f"{TIMESTAMP}.png")
        trajectory_output_filepath = os.path.join(TRAJECTORY_FIGUERES_DIR, trajectory_output_filename)
        # Omit 1d trajectory plotting, focus on the 2d one
        # Visualizer.plot_trajectory_1d_vs_time(trajectory=sample_trajectory, t_evals=t_eval)
        Visualizer.plot_trajectory_2d_space(trajectory=sample_trajectory, output_path=trajectory_output_filepath)

    ######################
    #### Evaluation ######
    ######################
    x1_hat = list(traj)[-1].reshape(x0.shape)
    for j in range(len(x1.shape)):
        assert x1.shape[j] == x1_hat.shape[j]
    logger.info("*** Starting the evaluation process ***")
    eval_result = TransportEvaluator.evaluate_sinkhorn_by_blur(x=x1, y=x1_hat)
    SEP_LINE_LEN = 50
    HEADER_TEXT = "Sinkhorn Results Summary"

    logger.info(
        f"\n{'=' * SEP_LINE_LEN}\n"
        f"{HEADER_TEXT.center(SEP_LINE_LEN)}\n"
        f"{'=' * SEP_LINE_LEN}\n"
        f"  ODE Solver Method    : {ode_solver_method}\n"
        f"  VT Trajectory Model  : {traj_model}\n"
        f"  Num Reflows          : {num_reflows}\n"
        f"  Inference Samples    : {x1.shape[0]:,}\n"
        f"  Inference Time       : {inference_time_seconds:.2f}s\n"
        f"  Evaluations (t)      : {len(t_eval)}\n"
        f"  Solver Steps         : "
        f"{len(t_eval) - 1 if ode_solver_method in InferenceHandler.FIXED_GRID_METHODS else 'adaptive'}\n"
        f"  Eval Results         : {eval_result}\n"
        f"{'=' * SEP_LINE_LEN}"
    )

    #######################################
    ### Generation Results Visualization ##
    #######################################
    if args.skip_figures:
        logger.info("--skip-figures given: no inference figure.")
        logger.info(f"Inference and evaluation process finished successfully!")
        sys.exit(0)

    filename = (f"inference_"
                f"{dataset_name}_"
                f"model_arch_{model_arch_name}_"
                f"data_params_{data_params_flat}_"
                f"timestamp_{TIMESTAMP}_"
                f"trajectory_model_{traj_model}_"
                f"ode_solver_method_{ode_solver_method}_"
                f"num_reflows_{num_reflows}.png")
    figure_path = os.path.join(INFERENCE_FIGURES_DIR, filename)
    logger.info("Staring visualization...")
    titles_dict = {"many_well": "Many Well", "multiwell_ttd": "Multiwell (TTD Eq. 18)", "skewed_gaussian_2d": "Skewed Gaussian 2D",
                   "gaussian_mixture_2d": "Gaussian Mixture 2D"}
    if dataset_name in ["many_well", "multiwell_ttd", "skewed_gaussian_2d", "gaussian_mixture_2d"]:
        # Gaussian like plots
        title = titles_dict[dataset_name]
        logger.info(f"Visualizing {dataset_name}")
        x1_range = None
        x2_range = None
        if dataset_name == "skewed_gaussian_2d":
            x1_range = (-6, 6)  # via experimentation
            x1_hat_range = (-6, 6)
        else:
            logger.warning("Setting plot range for x1 and x1_hat to be None and auto-detected by plot method. "
                           "Set it manually via experimentation")
        logger.info(f"Visualizing {dataset_name} and saving figure to {figure_path}...")
        Visualizer.plot_three_samples_nd_with_contours(x0=x0, x1=x1, x1_hat=x1_hat,
                                                       title=title,
                                                       x0_range=(-4, 4),
                                                       x1_range=x1_range, x1_hat_range=x2_range,
                                                       save_path=figure_path)

    elif dataset_name in ["circles"]:
        # scatter-like plots # TODO fix or modify
        Visualizer.plot_subplots_three_distributions(x0=x0.detach().cpu(), x1=x1.detach().cpu(),
                                                     x1_hat=x1_hat.detach().cpu(),
                                                     save_path=os.path.join(INFERENCE_FIGURES_DIR,
                                                                            f"{dataset_name}_{TIMESTAMP}.png"))
    else:
        raise NotImplementedError("dataset_name has not supported viz")
    logger.info("Inference figure saved in: {}".format(figure_path))
    logger.info(f"Inference and evaluation process finished successfully!")
