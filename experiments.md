This file to keep track of experiment and results for the TT-Flow project
___
## Overview: Experiment # 1 – # 3 (RecFlow with a regression NN for $v_t$)

Common setup for all three experiments:
* $v_t$ approximator: `VelocityFieldRegressionNet` (simple MLP regression net), hidden dim 128, depth 2, global trajectory model, Adam optimizer
* Data split: train / test / eval = 500,000 / 200,000 / 200,000 samples
  * **train**: used to train the model
  * **test**: used to evaluate the model during training epochs
  * **eval**: used for inference (final evaluation of generated samples)
* 1-RecFlow = rectified flow with 0 reflows, 2-RecFlow = 1 reflow
* ODE solvers compared: `euler`, `rk4`, `dopri8`, all with 1000 time points
* Inference: 200,000 samples are generated per run, the same size as the 200,000-sample eval pool. Reported inference times are for generating all 200K samples.
* Evaluation protocol (`TransportEvaluator.evaluate_sinkhorn_by_blur` in `ttflow/inference/inference_and_evaluation.py`):
  * Metric: debiased Sinkhorn divergence (`geomloss.SamplesLoss`, `p=2`), lower is better.
  * Sinkhorn is **not** computed on the full 200K pools. For each blur value, the evaluator runs **5 repeats**. Each repeat draws random subsets of **10,000** samples: two independent subsets from the real eval pool ($X_1, X_2$) and two from the generated pool ($Y_1, Y_2$).
  * Each repeat computes three values:
    * **generated–real**: $S(X_1, Y_1)$
    * **real–real**: $S(X_1, X_2)$, the sampling-noise floor that a perfect generator would reach
    * **generated–generated**: $S(Y_1, Y_2)$
  * The tables report the mean ± std (n−1) of each value over the 5 repeats.
  * Blur grid: 10 fixed values (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) plus 5 data-scale-aware values. These are 0.1×, 0.25×, 0.5×, 1× and 2× the median nearest-neighbour distance of 5,000 real samples, so the blur grid differs slightly between datasets.
* **Sinkhorn Δ** $= S(\text{generated}, \text{real}) - S(\text{real}, \text{real})$: the generated–real Sinkhorn divergence minus the real–real floor (lower is better, 0 is perfect).

### Inference time (s)

| Dataset | Solver | 1-RecFlow | 2-RecFlow |
|---|---|---|---|
| Experiment # 1: Skewed Gaussian 2D | `euler` | 113.27 | 117.14 |
| Experiment # 1: Skewed Gaussian 2D | `rk4` | 453.40 | 469.95 |
| Experiment # 1: Skewed Gaussian 2D | `dopri8` | 611.76 | 222.43 |
| Experiment # 2: Many-well, total dim 8, many-well dim 4 | `euler` | 5.02 | 8.33 |
| Experiment # 2: Many-well, total dim 8, many-well dim 4 | `rk4` | 29.10 | 35.51 / 26.80 |
| Experiment # 2: Many-well, total dim 8, many-well dim 4 | `dopri8` | 41.75 | 23.87 |
| Experiment # 3: Many-well, total dim 8, many-well dim 8 | `euler` | 6.77 | 13.34 |
| Experiment # 3: Many-well, total dim 8, many-well dim 8 | `rk4` | 24.88 | 36.17 |
| Experiment # 3: Many-well, total dim 8, many-well dim 8 | `dopri8` | 60.79 | 23.31 |

### Summary across datasets

Sinkhorn Δ = generated–real Sinkhorn minus real–real Sinkhorn, averaged over blur ≤ 0.2 and over the three solvers.

| Dataset | 1-RecFlow Sinkhorn Δ | 2-RecFlow Sinkhorn Δ | Change with reflow | Blurs where 2-RF is significantly worse | `dopri8` speed-up from reflow |
|---|---|---|---|---|---|
| Experiment # 1: Skewed Gaussian 2D | 0.0008–0.0009 | 0.0009–0.0010 | ≈ no change (+10%) | 2–3 / 15, scattered | 2.75× (611.8 → 222.4 s) |
| Experiment # 2: MW 8/4 | 0.076–0.085 | 0.101–0.107 | **+30%** | 6–8 / 15, mostly blur ≤ 0.2 | 1.75× (41.8 → 23.9 s) |
| Experiment # 3: MW 8/8 | 0.081–0.088 | 0.149–0.153 | **+80%** | 14–15 / 15, every scale | 2.6× (60.8 → 23.3 s) |


1. **The reflow consistently speeds up the adaptive solver only.** `dopri8` gets 1.75–2.75× faster after one reflow on every dataset, which indicates straighter learned trajectories. Fixed-step `euler` and `rk4` always make the same 1000-step evaluations, so their time differences are run-to-run noise.
2. **The quality cost of the reflow grows with dataset difficulty.** It is negligible on the 2D skewed Gaussian, +30% Sinkhorn Δ on Experiment # 2 (MW 8/4) and +80% on Experiment # 3 (MW 8/8). With this regression net, 2-RecFlow trades sample quality for straightness on the many-well data.
3. **The ODE solver does not affect quality.** Within each dataset and RecFlow level, the spread between solvers at the smallest blur is at most one std: 0.0002 vs 0.0002 on Experiment # 1, 0.008 vs 0.009 on Experiment # 2 and 0.008 vs 0.026 on Experiment # 3. `euler` is the cost-optimal choice: 4–9× cheaper on 1-RecFlow.
4. **Next checks for 2-RecFlow on many-well:**
   * Which solver and step count were used to generate the reflow couplings. Errors in the 1-RecFlow samples become the training target.
   * Whether hidden dim 128 is enough capacity to fit the reflowed field.
   * The inference figures, to check whether the 2-RecFlow samples drop modes or put mass between wells.
5. Many of the many-well inference runs (Experiment # 2 and # 3) exit with `SIGSEGV` (exit code 139) *after* finishing successfully, while the process shuts down. Results and figures are written before the crash.

___
### Experiment # 1
**Skewed Gaussian 2D, RecFlow with a regression NN**

* Target dataset $\pi_1$: skewed Gaussian 2D with mean $[0, 0]$, cov $I_2$, shape $[5, 5]$
* Model: `VelocityFieldRegressionNet`, hidden dim 128, depth 2, Adam
* Model artifacts: _TODO (links to be added)_
* Artifacts: `experiments_and_results/11/{1-Recflow,2-RecFlow}/{euler,rk4,dopri8}`
* Source of results: `experiments_and_results/11/desc.md`

#### Inference time (s), 200,000 samples

| Solver | 1-RecFlow time (s) | 2-RecFlow time (s) |
|---|---|---|
| `euler` | 113.27 | 117.14 |
| `rk4` | 453.40 | 469.95 |
| `dopri8` | 611.76 | 222.43 |

#### Sinkhorn divergence: real vs generated (mean ± std, lower is better)

RF = RecFlow. The real–real column is the floor.

| blur | real–real (floor) | 1-RF euler | 1-RF rk4 | 1-RF dopri8 | 2-RF euler | 2-RF rk4 | 2-RF dopri8 |
|---|---|---|---|---|---|---|---|
| 0.001878 | 0.0018 ± 0.0003 | 0.0027 ± 0.0002 | 0.0025 ± 0.0003 | 0.0025 ± 0.0001 | 0.0025 ± 0.0006 | 0.0029 ± 0.0006 | 0.0027 ± 0.0002 |
| 0.004696 | 0.0016 ± 0.0001 | 0.0025 ± 0.0006 | 0.0026 ± 0.0006 | 0.0025 ± 0.0005 | 0.0029 ± 0.0006 | 0.0030 ± 0.0007 | 0.0028 ± 0.0006 |
| 0.009392 | 0.0017 ± 0.0002 | 0.0025 ± 0.0003 | 0.0027 ± 0.0009 | 0.0028 ± 0.0005 | 0.0023 ± 0.0002 | 0.0027 ± 0.0006 | 0.0023 ± 0.0005 |
| 0.01 | 0.0018 ± 0.0003 | 0.0025 ± 0.0006 | 0.0026 ± 0.0004 | 0.0027 ± 0.0006 | 0.0027 ± 0.0006 | 0.0031 ± 0.0007 | 0.0028 ± 0.0003 |
| 0.01878 | 0.0016 ± 0.0002 | 0.0027 ± 0.0005 | 0.0028 ± 0.0008 | 0.0024 ± 0.0004 | 0.0024 ± 0.0010 | 0.0023 ± 0.0004 | 0.0027 ± 0.0006 |
| 0.02 | 0.0018 ± 0.0003 | 0.0023 ± 0.0002 | 0.0021 ± 0.0003 | 0.0023 ± 0.0002 | 0.0027 ± 0.0003 | 0.0028 ± 0.0006 | 0.0027 ± 0.0006 |
| 0.03757 | 0.0016 ± 0.0003 | 0.0026 ± 0.0005 | 0.0022 ± 0.0003 | 0.0027 ± 0.0006 | 0.0024 ± 0.0006 | 0.0024 ± 0.0004 | 0.0025 ± 0.0003 |
| 0.05 | 0.0013 ± 0.0002 | 0.0019 ± 0.0002 | 0.0020 ± 0.0002 | 0.0019 ± 0.0002 | 0.0024 ± 0.0003 | 0.0024 ± 0.0005 | 0.0023 ± 0.0004 |
| 0.1 | 0.0015 ± 0.0002 | 0.0023 ± 0.0004 | 0.0024 ± 0.0003 | 0.0025 ± 0.0008 | 0.0022 ± 0.0002 | 0.0023 ± 0.0005 | 0.0021 ± 0.0005 |
| 0.2 | 9.36e-04 ± 6.9e-05 | 0.0019 ± 0.0006 | 0.0022 ± 0.0003 | 0.0021 ± 0.0003 | 0.0016 ± 0.0002 | 0.0015 ± 0.0003 | 0.0014 ± 0.0003 |
| 0.5 | 6.74e-04 ± 1.3e-04 | 0.0011 ± 0.0005 | 0.0013 ± 0.0004 | 0.0011 ± 0.0003 | 0.0014 ± 0.0005 | 0.0013 ± 0.0003 | 0.0015 ± 0.0004 |
| 1 | 4.44e-04 ± 2.1e-04 | 9.05e-04 ± 2.3e-04 | 9.33e-04 ± 6.6e-04 | 0.0011 ± 0.0005 | 7.72e-04 ± 3.3e-04 | 0.0010 ± 0.0008 | 0.0012 ± 0.0009 |
| 2 | 2.12e-04 ± 9.5e-05 | 5.78e-04 ± 3.6e-04 | 6.66e-04 ± 1.7e-04 | 7.26e-04 ± 3.6e-04 | 7.42e-04 ± 2.8e-04 | 0.0013 ± 0.0010 | 9.65e-04 ± 5.1e-04 |
| 5 | 1.90e-04 ± 2.3e-04 | 2.88e-04 ± 1.9e-04 | 4.24e-04 ± 2.6e-04 | 3.73e-04 ± 1.7e-04 | 8.14e-04 ± 3.6e-04 | 0.0012 ± 0.0004 | 9.82e-04 ± 3.9e-04 |
| 10 | 3.15e-05 ± 1.3e-05 | 2.01e-04 ± 1.2e-04 | 3.35e-04 ± 2.3e-04 | 5.33e-04 ± 1.7e-04 | 7.54e-04 ± 6.0e-04 | 0.0010 ± 0.0005 | 6.57e-04 ± 4.3e-04 |

#### Analysis: 1-RecFlow vs 2-RecFlow
* **Both models are essentially at the noise floor.** At blur ≤ 0.2, all six runs score 0.0019–0.0031, against a real–real floor of 0.0009–0.0018. That is a Sinkhorn Δ of only about 0.001, so this 2D target is learned well by both models.
* **1-RecFlow and 2-RecFlow are indistinguishable at local scales.** 2-RF is significantly worse at only 2–3 of 15 blurs per solver, and those blurs are scattered (0.02, 0.05, 5, 10). For `rk4` and `dopri8`, 2-RF is even slightly better at blur 0.2. This pattern is noise, not a trend.
* **There is one consistent small regression at large blur.** At blur = 5, all three solvers are significantly worse after the reflow: 2.9–4.2e-4 becomes 8.1e-4–1.2e-3. Large blurs mostly measure global moments such as mean and spread, so this points to a slight global shift or scale error in the 2-RF samples. In absolute terms it is still about 1e-3.
* **Speed:** the reflow cuts `dopri8` time from 611.8 s to 222.4 s (2.75×), the largest speed-up of the three datasets. `euler` (113 → 117 s) and `rk4` (453 → 470 s) are unchanged, as expected for fixed-step solvers.
* **Takeaway:** on this dataset the reflow straightens trajectories at no meaningful quality cost. `euler` with 1-RecFlow is still cheapest overall (113 s), and `dopri8` with 2-RecFlow is the best adaptive option.

#### Figures

Click an image to open it at full size. Inference = base distribution, target and generated samples. Trajectories = $x_t$ per dimension over time. 2D trajectories = the same paths in the plane ($N = 100$).

##### 1-RecFlow

| Solver | Inference | Trajectories over time | 2D trajectories |
|---|---|---|---|
| `euler` | <a href="experiments_and_results/11/1-Recflow/euler/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T13%3A16%3A01.415296_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png"><img src="experiments_and_results/11/1-Recflow/euler/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T13%3A16%3A01.415296_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/euler/rectified_flow_trajectories.png"><img src="experiments_and_results/11/1-Recflow/euler/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/euler/rectified_flow_2d_space.png"><img src="experiments_and_results/11/1-Recflow/euler/rectified_flow_2d_space.png" width="300"></a> |
| `rk4` | <a href="experiments_and_results/11/1-Recflow/rk4/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T13%3A54%3A22.462119_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png"><img src="experiments_and_results/11/1-Recflow/rk4/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T13%3A54%3A22.462119_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/rk4/rectified_flow_trajectories.png"><img src="experiments_and_results/11/1-Recflow/rk4/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/rk4/rectified_flow_2d_space.png"><img src="experiments_and_results/11/1-Recflow/rk4/rectified_flow_2d_space.png" width="300"></a> |
| `dopri8` | <a href="experiments_and_results/11/1-Recflow/dopri8/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T14%3A56%3A01.440745_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png"><img src="experiments_and_results/11/1-Recflow/dopri8/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T14%3A56%3A01.440745_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/dopri8/rectified_flow_trajectories.png"><img src="experiments_and_results/11/1-Recflow/dopri8/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/1-Recflow/dopri8/rectified_flow_2d_space.png"><img src="experiments_and_results/11/1-Recflow/dopri8/rectified_flow_2d_space.png" width="300"></a> |

##### 2-RecFlow

| Solver | Inference | Trajectories over time | 2D trajectories |
|---|---|---|---|
| `euler` | <a href="experiments_and_results/11/2-RecFlow/euler/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T16%3A21%3A36.591728_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png"><img src="experiments_and_results/11/2-RecFlow/euler/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T16%3A21%3A36.591728_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/euler/rectified_flow_trajectories.png"><img src="experiments_and_results/11/2-RecFlow/euler/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/euler/rectified_flow_2d_space.png"><img src="experiments_and_results/11/2-RecFlow/euler/rectified_flow_2d_space.png" width="300"></a> |
| `rk4` | <a href="experiments_and_results/11/2-RecFlow/rk4/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T16%3A42%3A53.595629_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png"><img src="experiments_and_results/11/2-RecFlow/rk4/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T16%3A42%3A53.595629_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/rk4/rectified_flow_trajectories.png"><img src="experiments_and_results/11/2-RecFlow/rk4/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/rk4/rectified_flow_2d_space.png"><img src="experiments_and_results/11/2-RecFlow/rk4/rectified_flow_2d_space.png" width="300"></a> |
| `dopri8` | <a href="experiments_and_results/11/2-RecFlow/dopri8/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T17%3A22%3A45.728598_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png"><img src="experiments_and_results/11/2-RecFlow/dopri8/inference_skewed_gaussian_2d_data_params_mean_%5B0.0%2C%200.0%5D_cov_%5B%5B1.0%2C%200.0%5D%2C%20%5B0.0%2C%201.0%5D%5D_shape_%5B5.0%2C%205.0%5D_timestamp_2026-10-28T17%3A22%3A45.728598_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/dopri8/rectified_flow_trajectories.png"><img src="experiments_and_results/11/2-RecFlow/dopri8/rectified_flow_trajectories.png" width="300"></a> | <a href="experiments_and_results/11/2-RecFlow/dopri8/rectified_flow_2d_space.png"><img src="experiments_and_results/11/2-RecFlow/dopri8/rectified_flow_2d_space.png" width="300"></a> |

___
### Experiment # 2
**Many-well, total dim 8, many-well dim 4, RecFlow with a regression NN**

* Data: many-well with total data dim 8 and many-well dim 4
* Model: `VelocityFieldRegressionNet`, hidden dim 128, depth 2, Adam
* Model artifacts: _TODO (links to be added)_
* Artifacts: `experiments_and_results/12/{1-RecFlow,2-RecFlow}/{euler,rk4,dopri8}`
* Source of results: `experiments_and_results/12/desc.md`
* Note: `desc.md` contains two 2-RecFlow `rk4` runs (35.51 s and 26.80 s). Both are reported below as run 1 and run 2.

#### Inference time (s), 200,000 samples

| Solver | 1-RecFlow time (s) | 2-RecFlow time (s) |
|---|---|---|
| `euler` | 5.02 | 8.33 |
| `rk4` | 29.10 | 35.51 / 26.80 |
| `dopri8` | 41.75 | 23.87 |

#### Sinkhorn divergence: real vs generated (mean ± std, lower is better)

RF = RecFlow. The real–real column is the floor.

| blur | real–real (floor) | 1-RF euler | 1-RF rk4 | 1-RF dopri8 | 2-RF euler | 2-RF rk4 (run 1) | 2-RF rk4 (run 2) | 2-RF dopri8 |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.4808 ± 0.0035 | 0.5716 ± 0.0102 | 0.5634 ± 0.0113 | 0.5710 ± 0.0065 | 0.5823 ± 0.0033 | 0.5861 ± 0.0069 | 0.5858 ± 0.0088 | 0.5790 ± 0.0026 |
| 0.02 | 0.4846 ± 0.0047 | 0.5686 ± 0.0116 | 0.5679 ± 0.0118 | 0.5717 ± 0.0178 | 0.5911 ± 0.0099 | 0.5855 ± 0.0085 | 0.5840 ± 0.0073 | 0.5816 ± 0.0044 |
| 0.05 | 0.4792 ± 0.0055 | 0.5526 ± 0.0175 | 0.5557 ± 0.0037 | 0.5666 ± 0.0181 | 0.5870 ± 0.0064 | 0.5874 ± 0.0060 | 0.5946 ± 0.0173 | 0.5864 ± 0.0090 |
| 0.08691 | 0.4853 ± 0.0098 | 0.5578 ± 0.0043 | 0.5596 ± 0.0130 | 0.5752 ± 0.0108 | 0.5863 ± 0.0047 | 0.5868 ± 0.0084 | 0.5956 ± 0.0127 | 0.5832 ± 0.0117 |
| 0.1 | 0.4868 ± 0.0125 | 0.5554 ± 0.0111 | 0.5562 ± 0.0200 | 0.5627 ± 0.0155 | 0.5850 ± 0.0110 | 0.5901 ± 0.0098 | 0.5912 ± 0.0077 | 0.5843 ± 0.0104 |
| 0.2 | 0.4633 ± 0.0059 | 0.5398 ± 0.0269 | 0.5326 ± 0.0137 | 0.5421 ± 0.0173 | 0.5655 ± 0.0078 | 0.5655 ± 0.0076 | 0.5686 ± 0.0057 | 0.5696 ± 0.0075 |
| 0.2173 | 0.4512 ± 0.0063 | 0.5447 ± 0.0241 | 0.5279 ± 0.0153 | 0.5338 ± 0.0113 | 0.5559 ± 0.0079 | 0.5539 ± 0.0063 | 0.5549 ± 0.0059 | 0.5540 ± 0.0088 |
| 0.4345 | 0.2808 ± 0.0070 | 0.3524 ± 0.0211 | 0.3616 ± 0.0182 | 0.3496 ± 0.0108 | 0.3697 ± 0.0042 | 0.3676 ± 0.0062 | 0.3732 ± 0.0060 | 0.3684 ± 0.0107 |
| 0.5 | 0.2373 ± 0.0104 | 0.2950 ± 0.0162 | 0.2994 ± 0.0104 | 0.2933 ± 0.0040 | 0.3114 ± 0.0102 | 0.3132 ± 0.0166 | 0.3165 ± 0.0082 | 0.3115 ± 0.0060 |
| 0.8691 | 0.0726 ± 0.0045 | 0.1020 ± 0.0053 | 0.1121 ± 0.0085 | 0.1095 ± 0.0030 | 0.1129 ± 0.0062 | 0.1130 ± 0.0022 | 0.1163 ± 0.0037 | 0.1083 ± 0.0077 |
| 1 | 0.0504 ± 0.0019 | 0.0811 ± 0.0075 | 0.0777 ± 0.0075 | 0.0787 ± 0.0059 | 0.0795 ± 0.0035 | 0.0808 ± 0.0044 | 0.0821 ± 0.0080 | 0.0793 ± 0.0039 |
| 1.738 | 0.0066 ± 0.0007 | 0.0188 ± 0.0015 | 0.0175 ± 0.0022 | 0.0188 ± 0.0034 | 0.0209 ± 0.0034 | 0.0212 ± 0.0020 | 0.0225 ± 0.0030 | 0.0211 ± 0.0020 |
| 2 | 0.0036 ± 0.0005 | 0.0157 ± 0.0024 | 0.0153 ± 0.0024 | 0.0144 ± 0.0024 | 0.0171 ± 0.0037 | 0.0162 ± 0.0011 | 0.0174 ± 0.0017 | 0.0164 ± 0.0036 |
| 5 | 0.0011 ± 0.0004 | 0.0102 ± 0.0024 | 0.0095 ± 0.0016 | 0.0103 ± 0.0015 | 0.0084 ± 0.0014 | 0.0085 ± 0.0013 | 0.0074 ± 0.0018 | 0.0090 ± 0.0012 |
| 10 | 9.08e-04 ± 5.7e-04 | 0.0088 ± 0.0017 | 0.0103 ± 0.0010 | 0.0094 ± 0.0024 | 0.0077 ± 0.0031 | 0.0073 ± 0.0026 | 0.0078 ± 0.0029 | 0.0068 ± 0.0020 |

#### Analysis: 1-RecFlow vs 2-RecFlow
* **1-RecFlow is already about 17–19% above the floor at local scales.** At blur 0.01 it scores 0.563–0.572 against a floor of 0.481. The average Sinkhorn Δ over blur ≤ 0.2 is 0.076–0.085.
* **2-RecFlow is clearly worse at local scales.** At blur 0.01 it scores 0.579–0.586, and the average Sinkhorn Δ grows to 0.101–0.107 (+30%). It is significantly worse at 6–8 of 15 blurs for every solver, concentrated at blur ≤ 0.2–0.5, the scale of the individual wells.
* **The global structure is not degraded.** At large blurs (≥ 5), 2-RF is equal to or slightly better than 1-RF. At blur 10 it scores 0.0068–0.0078, against 0.0088–0.0103 for 1-RF. The reflow keeps the global mean and spread but loses accuracy *inside and between wells*.
* **Generated samples look less like real data internally.** The generated–generated Sinkhorn exceeds the real–real floor by 0.017 on average for 1-RF and by 0.040 for 2-RF, 2.3× more. The 2-RF samples have a different within-sample structure than the data, for example more diffuse wells or an uneven split of mass across wells. Check this in the figures.
* **Speed:** `dopri8` goes from 41.8 s to 23.9 s (1.75×). `euler` (5.0 → 8.3 s) and `rk4` (29.1 → 26.8 / 35.5 s across two runs) show only timing noise.
* **Takeaway:** for MW 8/4, use 1-RecFlow with `euler` (5 s, best or tied-best quality). The reflow is not worth it with the current regression net.

#### Figures

Click an image to open it at full size. Inference = base distribution, target and generated samples. Trajectories = $x_t$ over time.

##### 1-RecFlow

| Solver | Inference | Trajectories |
|---|---|---|
| `euler` | <a href="experiments_and_results/12/1-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T12%3A05%3A16.106224_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png"><img src="experiments_and_results/12/1-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T12%3A05%3A16.106224_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/12/1-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_euler_2026-11-09T12%3A05%3A16.106224.png"><img src="experiments_and_results/12/1-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_euler_2026-11-09T12%3A05%3A16.106224.png" width="380"></a> |
| `rk4` | <a href="experiments_and_results/12/1-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T16%3A45%3A30.447686_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png"><img src="experiments_and_results/12/1-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T16%3A45%3A30.447686_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/12/1-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-09T16%3A45%3A30.447686.png"><img src="experiments_and_results/12/1-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-09T16%3A45%3A30.447686.png" width="380"></a> |
| `dopri8` | <a href="experiments_and_results/12/1-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T17%3A00%3A49.368051_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png"><img src="experiments_and_results/12/1-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-09T17%3A00%3A49.368051_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/12/1-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-09T16%3A45%3A30.447686.png"><img src="experiments_and_results/12/1-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-09T16%3A45%3A30.447686.png" width="380"></a> |

> Note: the trajectory file in `1-RecFlow/dopri8/` is named `..._rk4_2026-11-09T16:45:30...`, the same as the `rk4` one. It is probably a copy of the `rk4` plot, not the `dopri8` trajectory.

##### 2-RecFlow

| Solver | Inference | Trajectories |
|---|---|---|
| `euler` | <a href="experiments_and_results/12/2-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-10T13%3A07%3A37.998060_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png"><img src="experiments_and_results/12/2-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-10T13%3A07%3A37.998060_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/12/2-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_euler_2026-11-10T13%3A07%3A37.998060.png"><img src="experiments_and_results/12/2-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_euler_2026-11-10T13%3A07%3A37.998060.png" width="380"></a> |
| `rk4` (run 1, 35.51 s) | <a href="experiments_and_results/12/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-10T15%3A25%3A01.875048_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png"><img src="experiments_and_results/12/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-10T15%3A25%3A01.875048_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png" width="380"></a> | — |
| `rk4` (run 2, 26.80 s) | <a href="experiments_and_results/12/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-11T02%3A52%3A08.126302_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png"><img src="experiments_and_results/12/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-11T02%3A52%3A08.126302_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/12/2-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-11T04%3A23%3A02.088221.png"><img src="experiments_and_results/12/2-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_rk4_2026-11-11T04%3A23%3A02.088221.png" width="380"></a> |
| `dopri8` | <a href="experiments_and_results/12/2-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-11T04%3A23%3A59.900696_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png"><img src="experiments_and_results/12/2-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_data_dim_8_many_well_dim_4_timestamp_2026-11-11T04%3A23%3A59.900696_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/12/2-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_dopri8_2026-11-11T04%3A23%3A59.900696.png"><img src="experiments_and_results/12/2-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_data_dim%3D8%2C%20many_well_dim%3D4_dopri8_2026-11-11T04%3A23%3A59.900696.png" width="380"></a> |

> Notes: the `rk4` trajectory plot has timestamp 2026-11-11T04:23:02, which matches neither `rk4` run. `2-RecFlow/rk4/` also holds an extra inference image from 2026-11-11T01:17:34 that is not in `desc.md`, and `2-RecFlow/euler/` holds three `rk4` inference images that seem misplaced. None of these are linked here.

___
### Experiment # 3
**Many-well, total dim 8, many-well dim 8, RecFlow with a regression NN**

* Data snapshot: `data-snapshots/experimental/data_snapshot_many_well_data_dim_8_many_well_dim_8_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-11-18T20:31:13.605688.pkl`
* Model: `VelocityFieldRegressionNet`, hidden dim 128, depth 2, Adam
* Model artifacts: _TODO (links to be added)_
* Artifacts: `experiments_and_results/13/{1-RecFlow,2-RecFlow}/{euler,rk4,dopri8}`
* Source of results:
  * 1-RecFlow: `experiments_and_results/13/desc.md`
  * 2-RecFlow: `logs/inference_2026-11-19T18-30-35.log`, produced by `scripts/run_inference.sh`

#### Inference time (s), 200,000 samples

| Solver | 1-RecFlow time (s) | 2-RecFlow time (s) |
|---|---|---|
| `euler` | 6.77 | 13.34 |
| `rk4` | 24.88 | 36.17 |
| `dopri8` | 60.79 | 23.31 |

#### Sinkhorn divergence: real vs generated (mean ± std, lower is better)

RF = RecFlow. The real–real column is the floor.

| blur | real–real (floor) | 1-RF euler | 1-RF rk4 | 1-RF dopri8 | 2-RF euler | 2-RF rk4 | 2-RF dopri8 |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.3306 ± 0.0084 | 0.4241 ± 0.0217 | 0.4246 ± 0.0200 | 0.4319 ± 0.0347 | 0.4822 ± 0.0107 | 0.4826 ± 0.0113 | 0.4848 ± 0.0111 |
| 0.02 | 0.3443 ± 0.0137 | 0.4265 ± 0.0284 | 0.4260 ± 0.0267 | 0.4387 ± 0.0202 | 0.4914 ± 0.0088 | 0.4872 ± 0.0111 | 0.4810 ± 0.0035 |
| 0.05 | 0.3359 ± 0.0051 | 0.4246 ± 0.0291 | 0.4214 ± 0.0416 | 0.4325 ± 0.0227 | 0.4982 ± 0.0123 | 0.4848 ± 0.0067 | 0.4893 ± 0.0086 |
| 0.06582 | 0.3356 ± 0.0172 | 0.4175 ± 0.0149 | 0.4115 ± 0.0226 | 0.4063 ± 0.0256 | 0.4862 ± 0.0079 | 0.4838 ± 0.0067 | 0.4843 ± 0.0069 |
| 0.1 | 0.3364 ± 0.0108 | 0.4136 ± 0.0177 | 0.3996 ± 0.0121 | 0.4121 ± 0.0183 | 0.4816 ± 0.0054 | 0.4842 ± 0.0050 | 0.4933 ± 0.0081 |
| 0.1646 | 0.3143 ± 0.0070 | 0.4055 ± 0.0150 | 0.3974 ± 0.0211 | 0.4002 ± 0.0117 | 0.4670 ± 0.0079 | 0.4596 ± 0.0030 | 0.4630 ± 0.0039 |
| 0.2 | 0.2986 ± 0.0104 | 0.3879 ± 0.0186 | 0.3851 ± 0.0118 | 0.3901 ± 0.0188 | 0.4591 ± 0.0130 | 0.4562 ± 0.0085 | 0.4595 ± 0.0140 |
| 0.3291 | 0.2260 ± 0.0135 | 0.2979 ± 0.0107 | 0.2937 ± 0.0108 | 0.3152 ± 0.0155 | 0.3664 ± 0.0113 | 0.3752 ± 0.0092 | 0.3731 ± 0.0071 |
| 0.5 | 0.1473 ± 0.0107 | 0.2175 ± 0.0152 | 0.2234 ± 0.0223 | 0.2227 ± 0.0147 | 0.2664 ± 0.0169 | 0.2656 ± 0.0141 | 0.2624 ± 0.0106 |
| 0.6582 | 0.1095 ± 0.0096 | 0.1566 ± 0.0163 | 0.1550 ± 0.0083 | 0.1588 ± 0.0328 | 0.1974 ± 0.0118 | 0.1916 ± 0.0095 | 0.1863 ± 0.0072 |
| 1 | 0.0566 ± 0.0067 | 0.0799 ± 0.0061 | 0.0749 ± 0.0088 | 0.0822 ± 0.0115 | 0.0938 ± 0.0036 | 0.0974 ± 0.0044 | 0.0977 ± 0.0067 |
| 1.316 | 0.0251 ± 0.0021 | 0.0336 ± 0.0030 | 0.0345 ± 0.0062 | 0.0354 ± 0.0052 | 0.0574 ± 0.0087 | 0.0565 ± 0.0089 | 0.0583 ± 0.0041 |
| 2 | 0.0063 ± 0.0015 | 0.0107 ± 0.0029 | 0.0106 ± 0.0017 | 0.0102 ± 0.0018 | 0.0201 ± 0.0030 | 0.0176 ± 0.0015 | 0.0205 ± 0.0024 |
| 5 | 0.0013 ± 0.0008 | 0.0031 ± 0.0009 | 0.0030 ± 0.0006 | 0.0033 ± 0.0007 | 0.0089 ± 0.0016 | 0.0080 ± 0.0020 | 0.0075 ± 0.0019 |
| 10 | 0.0013 ± 0.0005 | 0.0043 ± 0.0015 | 0.0032 ± 0.0006 | 0.0038 ± 0.0019 | 0.0073 ± 0.0022 | 0.0081 ± 0.0017 | 0.0092 ± 0.0025 |

#### Analysis: 1-RecFlow vs 2-RecFlow
* **1-RecFlow has a gap to the floor similar to MW 8/4.** At blur 0.01 it scores 0.424–0.432 against a floor of 0.331 (about 1.3×). The average Sinkhorn Δ over blur ≤ 0.2 is 0.081–0.088.
* **2-RecFlow is worse at every scale, the strongest regression of the three datasets.** At blur 0.01 it scores 0.482–0.485, and the average Sinkhorn Δ is 0.149–0.153 (+80%). It is significantly worse at 14–15 of 15 blurs for every solver.
* **Unlike MW 8/4, the degradation also reaches global scales.** At blur 2, the score roughly doubles (0.010–0.011 → 0.018–0.021). At blur 5 it rises about 2.5× (0.0030–0.0033 → 0.0075–0.0089). The 2-RF samples are off in both mode structure and global moments.
* **Generated samples look less like real data internally.** The generated–generated excess over the floor grows from 0.019 (1-RF) to 0.063 (2-RF), 3.4× more, versus 2.3× on Experiment # 2 (MW 8/4). The deterioration grows with the many-well dimension.
* **2-RecFlow is consistently worse, not noisily worse.** Its run-to-run std is lower: about 0.011 vs 0.026 at blur 0.01. The gap is systematic.
* **Speed:** `dopri8` goes from 60.8 s to 23.3 s (2.6×). `euler` (6.8 → 13.3 s) and `rk4` (24.9 → 36.2 s) look slower in the logged run, but a repeat run of the same 2-RF model gave 6.5 s and 27.6 s. This is system-load noise, not a real slowdown.
* **Takeaway:** for MW 8/8, 1-RecFlow is clearly better, and `euler` gives the same quality as `rk4` and `dopri8` at 4–9× lower cost. Fix the 2-RecFlow regression first, starting with coupling generation and model capacity, before scaling to higher many-well dimensions.

#### Figures

Click an image to open it at full size. Inference = base distribution, target and generated samples. Trajectories = $x_t$ over time.

##### 1-RecFlow

| Solver | Inference | Trajectories |
|---|---|---|
| `euler` | <a href="experiments_and_results/13/1-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T13%3A57%3A27.807370_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png"><img src="experiments_and_results/13/1-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T13%3A57%3A27.807370_trajectory_model_global_ode_solver_method_euler_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/13/1-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_euler_2026-11-19T13%3A57%3A27.807370.png"><img src="experiments_and_results/13/1-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_euler_2026-11-19T13%3A57%3A27.807370.png" width="380"></a> |
| `rk4` | <a href="experiments_and_results/13/1-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T16%3A54%3A18.089655_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png"><img src="experiments_and_results/13/1-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T16%3A54%3A18.089655_trajectory_model_global_ode_solver_method_rk4_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/13/1-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_rk4_2026-11-19T15%3A08%3A04.736096.png"><img src="experiments_and_results/13/1-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_rk4_2026-11-19T15%3A08%3A04.736096.png" width="380"></a> |
| `dopri8` | <a href="experiments_and_results/13/1-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T17%3A15%3A55.496969_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png"><img src="experiments_and_results/13/1-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T17%3A15%3A55.496969_trajectory_model_global_ode_solver_method_dopri8_num_reflows_0.png" width="380"></a> | <a href="experiments_and_results/13/1-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_dopri8_2026-11-19T17%3A15%3A55.496969.png"><img src="experiments_and_results/13/1-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_0_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_dopri8_2026-11-19T17%3A15%3A55.496969.png" width="380"></a> |

##### 2-RecFlow

| Solver | Inference | Trajectories |
|---|---|---|
| `euler` | <a href="experiments_and_results/13/2-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A30%3A38.692396_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png"><img src="experiments_and_results/13/2-RecFlow/euler/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A30%3A38.692396_trajectory_model_global_ode_solver_method_euler_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/13/2-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_euler_2026-11-19T18%3A30%3A38.692396.png"><img src="experiments_and_results/13/2-RecFlow/euler/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_euler_2026-11-19T18%3A30%3A38.692396.png" width="380"></a> |
| `rk4` | <a href="experiments_and_results/13/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A44%3A43.816150_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png"><img src="experiments_and_results/13/2-RecFlow/rk4/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A44%3A43.816150_trajectory_model_global_ode_solver_method_rk4_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/13/2-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_rk4_2026-11-19T18%3A44%3A43.816150.png"><img src="experiments_and_results/13/2-RecFlow/rk4/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_rk4_2026-11-19T18%3A44%3A43.816150.png" width="380"></a> |
| `dopri8` | <a href="experiments_and_results/13/2-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A54%3A11.595455_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png"><img src="experiments_and_results/13/2-RecFlow/dopri8/inference_many_well_model_arch_VelocityFieldRegressionNet_data_params_many_well_total_data_dim_8_many_well_dim_8_timestamp_2026-11-19T18%3A54%3A11.595455_trajectory_model_global_ode_solver_method_dopri8_num_reflows_1.png" width="380"></a> | <a href="experiments_and_results/13/2-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_dopri8_2026-11-19T18%3A54%3A11.595455.png"><img src="experiments_and_results/13/2-RecFlow/dopri8/trajectory_many_well_VelocityFieldRegressionNet_num_reflows_1_many_well_total_data_dim%3D8%2C%20many_well_dim%3D8_dopri8_2026-11-19T18%3A54%3A11.595455.png" width="380"></a> |

___
### Experiment # 4
**Many-well, total dim 8, many-well dim 8: which width and depth of the regression NN give the best out-of-sample Sinkhorn?**

**Question.** What is the best hyperparameter configuration of `VelocityFieldRegressionNet` in terms of **width** (hidden dim) and **depth**, using the Sinkhorn divergence between generated samples and the held-out eval samples as the metric?

**Design.** Two stages, each configuration trained **5 times independently**:
1. **Width sweep** at depth 2: hidden dim ∈ {32, 64, 128, 256, 512}.
2. **Depth sweep** at the best width from stage 1 (256): depth ∈ {2, 3, 4, 5}. Depth 2 reuses the five width-256 runs from stage 1.

Training does not set a seed, so the 5 runs differ in weight initialisation and data shuffling. Inference uses a fixed seed (42), so every model starts from the same prior samples.

**Setup**
* Data snapshot: `data-snapshots/experimental/data_snapshot_many_well_data_dim_8_many_well_dim_8_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-11-18T20:31:13.605688.pkl` (same as Experiment # 3)
* Model: `VelocityFieldRegressionNet`, global trajectory model, Gaussian prior, 1-RecFlow (0 reflows), Adam, lr 1e-3, batch size 2048, 200 epochs (no run stopped early), regularisation λ = 1e-3
* Inference: `dopri8`, 1000 time points, 200,000 samples. Sinkhorn protocol as in the overview (15 blurs, 5 repeats of 10,000-sample subsets).
* **Reported uncertainty is between training runs:** each cell is the mean ± std (n−1) over the **5 trained models** of each model's Sinkhorn value (itself a mean over 5 subset repeats). This is a different spread from the Experiment # 1–3 tables, where the std is over subset repeats of a single model.
* Model artifacts: `models/experimental/nn_expressiveness_depth_{2,3,4,5}/` (5 models per configuration)
* Scripts: `scripts/experiment_nn_expressiveness.sh` (training, `N_RUNS`, `HIDDEN_DIMS`, `NN_DEPTHS`) and `scripts/inference_several_models.sh` (inference)
* Source of results:
  * Training: `logs/experiment_nn_expressiveness_2026-11-26T09-49-36.log` (width), `logs/experiment_nn_expressiveness_2026-11-30T12-31-31.log` (depth)
  * Inference: `logs/inference_eval_nn_depth_2_5runs.log` (width), `logs/inference_eval_nn_width_256_depth_3_4_5_5runs.log` (depth)

#### Summary

Sinkhorn Δ = generated–real minus real–real, averaged over blur ≤ 0.2 (7 blurs), computed per model and then mean ± std over the 5 models. *p* = Welch t-test of each configuration's 5 Sinkhorn Δ values against width 256, depth 2.

| Width | Depth | Params | Test MSE | Sinkhorn Δ (blur ≤ 0.2) | Best / worst run Δ | *p* vs 256 / 2 | `dopri8` time (s) |
|---|---|---|---|---|---|---|---|
| 32 | 2 | 1.6k | 1.4870 ± 0.0011 | 0.162 ± 0.054 | 0.097 / 0.222 | 0.10 | 44 ± 11 |
| 64 | 2 | 5.3k | 1.4789 ± 0.0025 | 0.126 ± 0.060 | 0.062 / 0.211 | 0.50 | 69 ± 24 |
| 128 | 2 | 18.8k | 1.4789 ± 0.0027 | 0.115 ± 0.023 | 0.083 / 0.148 | 0.59 | 135 ± 117 |
| **256** | **2** | **70.4k** | 1.4763 ± 0.0019 | **0.102 ± 0.047** | 0.056 / 0.158 | n/a | 94 ± 13 |
| 512 | 2 | 272k | 1.4797 ± 0.0035 | 0.133 ± 0.026 | 0.089 / 0.148 | 0.23 | 191 ± 35 |
| 256 | 3 | 136k | 1.4721 ± 0.0032 | 0.112 ± 0.037 | 0.071 / 0.160 | 0.70 | 137 ± 8 |
| 256 | 4 | 202k | **1.4697 ± 0.0034** | **0.094 ± 0.056** | 0.041 / 0.156 | 0.83 | 202 ± 8 |
| 256 | 5 | 268k | 1.4814 ± 0.0243 | 0.111 ± 0.026 | 0.072 / 0.142 | 0.70 | 246 ± 11 |

The width-128 time includes one slow run; its median is about 90 s. The depth 5 test MSE includes one outlier run at 1.524. The other four runs are 1.467–1.475.

#### Sinkhorn divergence, width sweep (depth 2): real vs generated (mean ± std over 5 trained models)

| blur | real–real (floor) | width 32 | width 64 | width 128 | width 256 | width 512 |
|---|---|---|---|---|---|---|
| 0.01 | 0.3306 | 0.5072 ± 0.0563 | 0.4709 ± 0.0673 | 0.4460 ± 0.0292 | 0.4363 ± 0.0472 | 0.4789 ± 0.0284 |
| 0.02 | 0.3443 | 0.5030 ± 0.0510 | 0.4668 ± 0.0577 | 0.4527 ± 0.0226 | 0.4421 ± 0.0527 | 0.4725 ± 0.0335 |
| 0.05 | 0.3359 | 0.5011 ± 0.0530 | 0.4641 ± 0.0675 | 0.4558 ± 0.0251 | 0.4390 ± 0.0497 | 0.4695 ± 0.0249 |
| 0.06582 | 0.3356 | 0.4820 ± 0.0532 | 0.4443 ± 0.0460 | 0.4455 ± 0.0233 | 0.4242 ± 0.0382 | 0.4623 ± 0.0260 |
| 0.1 | 0.3364 | 0.4872 ± 0.0548 | 0.4488 ± 0.0577 | 0.4419 ± 0.0198 | 0.4266 ± 0.0404 | 0.4585 ± 0.0196 |
| 0.1646 | 0.3143 | 0.4722 ± 0.0526 | 0.4435 ± 0.0557 | 0.4328 ± 0.0211 | 0.4246 ± 0.0501 | 0.4489 ± 0.0327 |
| 0.2 | 0.2986 | 0.4737 ± 0.0624 | 0.4395 ± 0.0730 | 0.4247 ± 0.0269 | 0.4137 ± 0.0548 | 0.4380 ± 0.0266 |
| 0.3291 | 0.2260 | 0.3918 ± 0.0599 | 0.3534 ± 0.0651 | 0.3386 ± 0.0269 | 0.3299 ± 0.0595 | 0.3593 ± 0.0282 |
| 0.5 | 0.1473 | 0.2984 ± 0.0518 | 0.2788 ± 0.0685 | 0.2531 ± 0.0195 | 0.2345 ± 0.0483 | 0.2704 ± 0.0353 |
| 0.6582 | 0.1095 | 0.2258 ± 0.0501 | 0.1987 ± 0.0587 | 0.1870 ± 0.0144 | 0.1717 ± 0.0390 | 0.1981 ± 0.0182 |
| 1 | 0.0566 | 0.1162 ± 0.0245 | 0.1137 ± 0.0340 | 0.0988 ± 0.0118 | 0.0961 ± 0.0252 | 0.1120 ± 0.0194 |
| 1.316 | 0.0251 | 0.0541 ± 0.0114 | 0.0525 ± 0.0167 | 0.0483 ± 0.0075 | 0.0454 ± 0.0091 | 0.0546 ± 0.0090 |
| 2 | 0.0063 | 0.0206 ± 0.0051 | 0.0231 ± 0.0103 | 0.0212 ± 0.0057 | 0.0180 ± 0.0055 | 0.0256 ± 0.0055 |
| 5 | 0.0013 | 0.0086 ± 0.0026 | 0.0136 ± 0.0082 | 0.0114 ± 0.0047 | 0.0091 ± 0.0034 | 0.0138 ± 0.0040 |
| 10 | 0.0013 | 0.0094 ± 0.0028 | 0.0136 ± 0.0083 | 0.0104 ± 0.0043 | 0.0090 ± 0.0048 | 0.0130 ± 0.0050 |

#### Sinkhorn divergence, depth sweep (width 256): real vs generated (mean ± std over 5 trained models)

| blur | real–real (floor) | depth 2 | depth 3 | depth 4 | depth 5 |
|---|---|---|---|---|---|
| 0.01 | 0.3306 | 0.4363 ± 0.0472 | 0.4537 ± 0.0469 | 0.4251 ± 0.0556 | 0.4444 ± 0.0236 |
| 0.02 | 0.3443 | 0.4421 ± 0.0527 | 0.4570 ± 0.0431 | 0.4337 ± 0.0543 | 0.4532 ± 0.0337 |
| 0.05 | 0.3359 | 0.4390 ± 0.0497 | 0.4478 ± 0.0260 | 0.4389 ± 0.0572 | 0.4480 ± 0.0253 |
| 0.06582 | 0.3356 | 0.4242 ± 0.0382 | 0.4362 ± 0.0340 | 0.4227 ± 0.0570 | 0.4384 ± 0.0234 |
| 0.1 | 0.3364 | 0.4266 ± 0.0404 | 0.4424 ± 0.0338 | 0.4205 ± 0.0467 | 0.4378 ± 0.0257 |
| 0.1646 | 0.3143 | 0.4246 ± 0.0501 | 0.4257 ± 0.0369 | 0.4155 ± 0.0580 | 0.4349 ± 0.0248 |
| 0.2 | 0.2986 | 0.4137 ± 0.0548 | 0.4188 ± 0.0440 | 0.3987 ± 0.0636 | 0.4182 ± 0.0326 |
| 0.3291 | 0.2260 | 0.3299 ± 0.0595 | 0.3373 ± 0.0410 | 0.3145 ± 0.0514 | 0.3347 ± 0.0301 |
| 0.5 | 0.1473 | 0.2345 ± 0.0483 | 0.2636 ± 0.0319 | 0.2345 ± 0.0516 | 0.2621 ± 0.0395 |
| 0.6582 | 0.1095 | 0.1717 ± 0.0390 | 0.1819 ± 0.0233 | 0.1762 ± 0.0549 | 0.1922 ± 0.0264 |
| 1 | 0.0566 | 0.0961 ± 0.0252 | 0.1066 ± 0.0197 | 0.1001 ± 0.0347 | 0.1108 ± 0.0185 |
| 1.316 | 0.0251 | 0.0454 ± 0.0091 | 0.0542 ± 0.0083 | 0.0547 ± 0.0190 | 0.0623 ± 0.0147 |
| 2 | 0.0063 | 0.0180 ± 0.0055 | 0.0244 ± 0.0046 | 0.0263 ± 0.0131 | 0.0312 ± 0.0104 |
| 5 | 0.0013 | 0.0091 ± 0.0034 | 0.0154 ± 0.0033 | 0.0167 ± 0.0126 | 0.0218 ± 0.0089 |
| 10 | 0.0013 | 0.0090 ± 0.0048 | 0.0146 ± 0.0044 | 0.0172 ± 0.0118 | 0.0220 ± 0.0103 |

#### Analysis
* **Answer to the question: width 256, depth 2.** It has the lowest mean Sinkhorn at 14 of 15 blurs in the width sweep. In the depth sweep only depth 4 matches it (Sinkhorn Δ 0.094 vs 0.102). Depth 4 has 2.9× the parameters and is 2.1× slower at inference (202 s vs 94 s). Width 256, depth 2 is therefore the best choice for quality per parameter and per inference second.
* **No difference between configurations is statistically significant with 5 runs.** The spread between training runs (std 0.023–0.060 in Sinkhorn Δ) is as large as the differences between configurations. Against width 256, depth 2, every *p* is ≥ 0.10. The closest is width 32, which is 0.060 worse with *p* = 0.10. The ranking above is the best estimate from this data, not a proven ordering. With these effect sizes and spreads, about 10–12 runs per configuration would be needed to separate width 32 from width 256 at *p* < 0.05 with 80% power.
* **Trends, read with that caveat:**
  * **Width:** quality improves from 32 to 128–256 and drops back at 512. Hyperparameters were not retuned for the widest network, so the drop at 512 may partly be undertraining rather than too much capacity.
  * **Depth:** no monotone trend; depths 2 and 4 come out ahead of 3 and 5. At coarse scales (blur ≥ 1.3) depth 2 is the best configuration of all, and deeper networks are progressively worse. At blur 10, depth 2 scores 0.009 against 0.022 for depth 5.
* **Test MSE does not predict Sinkhorn.**
  * Test MSE separates configurations clearly, where Sinkhorn does not: width 32 vs 256 has *p* < 1e-4, and depth 2 vs 4 has *p* = 0.009.
  * Those differences don't carry over to the samples. Going from depth 2 to 4 lowers the test MSE steadily, yet the Sinkhorn values stay within noise.
  * The depth-5 run with by far the worst test MSE (1.524) produced one of the best sample sets (Sinkhorn 0.408 at blur 0.01).
  * Choose models by a metric computed on generated samples, not by the flow-matching loss.
* **Capacity is not what limits quality.** Every configuration stays well above the real–real floor at every blur. The best mean is still about 0.09 above the floor at blur 0.01, a gap larger than the whole range covered by width and depth. With 1-RecFlow, the flow-matching target averages over crossing trajectories, which sets a floor that a bigger network cannot get below. Improvements should come from the coupling and trajectory side (reflow, segmentation) rather than from more capacity.
* **Relation to Experiment # 3.** Experiment # 3's 1-RecFlow model (width 128, depth 2, a single run) had Sinkhorn Δ 0.081–0.088. The 5-run width-128 range here is 0.083–0.148, so that single run was at the lucky end of the spread. Comparisons with that model in Experiments # 3 and # 5 should allow for variation between runs of about ±0.03–0.05.
* **Single-run sweeps are misleading.** A first single-run width sweep (25 Nov, `logs/inference_eval_nn_diff_dims.log`) gave a zig-zag with 512 worst and 64 and 256 best. Averaging over 5 runs per configuration produces the smoother curve above.
* **Operational note.** As in Experiments # 2–3, `inference_and_evaluation.py` often segfaults after finishing. In this experiment it also often **deadlocked while saving the inference figure**: 22 of 40 runs, always after the Sinkhorn results were logged. A watchdog killed those runs. Every one of the 40 models has complete Sinkhorn results.

___
### Experiment # 5
**Many-well, total dim 8, many-well dim 8: how much capacity does a 2-RecFlow student need? (fixed teacher, NN students of decreasing width)**

**Question.** Straighter trajectories should make the velocity field simpler to approximate. If so, a reflow (2-RecFlow) model should need **less capacity** than a 1-RecFlow model. How does 2-RecFlow sample quality change as the student network gets narrower, when the teacher (and so the reflow couplings) stays fixed?

This is the first part of the planned Experiment # 5 (NN teacher → smaller NN student, see [WORK_PLAN.md](WORK_PLAN.md)). It uses a single segment ($K = 1$, no PeRFlow segmentation) and $d = 8$ only.

**Design.**
* **Why a fixed teacher.** The default reflow in `vt_trainer.py` (`--reflow-iterations 1`) is a *self*-reflow: the same network generates its own couplings and then keeps training on them, so the teacher and the student are one network. Shrinking the width would then shrink the teacher too, and a worse result could come from worse couplings rather than from a too-small student. A new **fixed-teacher mode** in `vt_trainer.py` (`--teacher-artifact-path`, documented in its module docstring) separates the two.
* **Teacher:** one 1-RecFlow model from Experiment # 4 (width 256, depth 2), the run with the **median** Sinkhorn Δ of the five (0.082; the five range from 0.056 to 0.158). The median was chosen over the best run so that the teacher is typical, not lucky.
* **Couplings:** $z_0 \sim \mathcal N(0, I)$, $z_1 = $ the teacher's `dopri8` ODE solution from $z_0$ (1000 time points), 500,000 train and 200,000 test pairs. Generated **once** and cached, so every student trains on exactly the same pairs.
* **Students:** new, randomly initialised `VelocityFieldRegressionNet`s of depth 2 and width ∈ {256, 128, 64, 32, 16}, trained once on the couplings (straight-line targets $z_1 - z_0$). **5 independent runs per width**, 25 students in total.
* **Comparison:** the 1-RecFlow width sweep of Experiment # 4 (same data, same depth, 5 runs per width) and the teacher itself.

**Setup**
* Data snapshot: `data-snapshots/experimental/data_snapshot_many_well_data_dim_8_many_well_dim_8_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-11-18T20:31:13.605688.pkl` (same as Experiments # 3 and # 4)
* Teacher: `models/experimental/nn_expressiveness_depth_2/vt_..._hidden_dim_256_depth_2_..._timestamp_2026-11-26T15:01:07.764511.pkl`
* Student training: same as Experiment # 4 (Adam, lr 1e-3, batch size 2048, 200 epochs with no run stopped early, regularisation λ = 1e-3), global trajectory model, Gaussian prior
* Inference: `dopri8`, 1000 time points, 200,000 samples, seed 42. Sinkhorn protocol as in the overview (15 blurs, 5 repeats of 10,000-sample subsets).
* **Reported uncertainty is between training runs** (mean ± std over the 5 students of each width), as in Experiment # 4.
* Model artifacts and cached couplings: `models/experimental/smaller_student_teacher_w256_d2/`. Each student artifact stores `models = [teacher, student]` and `reflows = 1`; inference uses the student.
* Scripts: `scripts/experiment_smaller_student.sh` (teacher couplings, student training, then inference; settings `TEACHER`, `WIDTHS`, `DEPTH`, `N_RUNS`, `COUPLING_SOLVER`)
* Source of results:
  * Training: `logs/experiment_nn_expressiveness_2026-12-13T12-37-54.log`
  * Inference: `logs/inference_eval_smaller_student_2026-12-13T12-37-54.log`

#### Summary

Sinkhorn Δ = generated–real minus real–real, averaged over blur ≤ 0.2 (7 blurs), per model, then mean ± std over the 5 students. *p* = Welch t-test on the 5 Sinkhorn Δ values. The 1-RecFlow columns are copied from Experiment # 4. **Teacher: Sinkhorn Δ 0.082, `dopri8` 115 s.**

| Width | Params | Student test MSE | 2-RF Sinkhorn Δ | Best / worst run Δ | *p* vs 2-RF width 256 | 1-RF Sinkhorn Δ (Exp. # 4) | *p* 2-RF vs 1-RF | 2-RF `dopri8` time (s) | 1-RF `dopri8` time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 70.4k | 0.00942 ± 0.00015 | 0.146 ± 0.007 | 0.138 / 0.155 | n/a | 0.102 ± 0.047 | 0.10 | 44 ± 1 | 94 ± 13 |
| 128 | 18.8k | 0.00925 ± 0.00029 | 0.142 ± 0.006 | 0.138 / 0.153 | 0.39 | 0.115 ± 0.023 | 0.05 | 22 ± 1 | 135 ± 117 |
| 64 | 5.3k | 0.00950 ± 0.00044 | 0.145 ± 0.004 | 0.142 / 0.152 | 0.75 | 0.126 ± 0.060 | 0.52 | 19 ± 1 | 69 ± 24 |
| 32 | 1.6k | 0.00987 ± 0.00048 | 0.143 ± 0.005 | 0.137 / 0.149 | 0.35 | 0.162 ± 0.054 | 0.48 | 17 ± 1 | 44 ± 11 |
| 16 | 0.6k | 0.01227 ± 0.00071 | 0.144 ± 0.003 | 0.141 / 0.148 | 0.58 | n/a | n/a | 18 ± 2 | n/a |

The student test MSE is measured against the teacher couplings ($z_1 - z_0$ targets), so it is **not comparable** with the 1-RecFlow test MSE of Experiment # 4 (≈ 1.48), whose targets come from random (prior, data) pairs.

#### Sinkhorn divergence: real vs generated (mean ± std over 5 students)

| blur | real–real (floor) | teacher (1-RF, width 256) | width 256 | width 128 | width 64 | width 32 | width 16 |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.3306 | 0.4086 | 0.4761 ± 0.0088 | 0.4740 ± 0.0066 | 0.4751 ± 0.0040 | 0.4728 ± 0.0042 | 0.4733 ± 0.0025 |
| 0.02 | 0.3443 | 0.4344 | 0.4818 ± 0.0079 | 0.4786 ± 0.0088 | 0.4827 ± 0.0029 | 0.4809 ± 0.0049 | 0.4842 ± 0.0048 |
| 0.05 | 0.3359 | 0.4208 | 0.4864 ± 0.0058 | 0.4835 ± 0.0054 | 0.4825 ± 0.0089 | 0.4811 ± 0.0059 | 0.4856 ± 0.0045 |
| 0.06582 | 0.3356 | 0.4042 | 0.4862 ± 0.0077 | 0.4818 ± 0.0062 | 0.4833 ± 0.0051 | 0.4811 ± 0.0052 | 0.4803 ± 0.0030 |
| 0.1 | 0.3364 | 0.4061 | 0.4784 ± 0.0051 | 0.4733 ± 0.0077 | 0.4762 ± 0.0049 | 0.4751 ± 0.0050 | 0.4771 ± 0.0032 |
| 0.1646 | 0.3143 | 0.4037 | 0.4644 ± 0.0092 | 0.4590 ± 0.0053 | 0.4627 ± 0.0035 | 0.4608 ± 0.0076 | 0.4606 ± 0.0042 |
| 0.2 | 0.2986 | 0.3945 | 0.4468 ± 0.0090 | 0.4430 ± 0.0069 | 0.4489 ± 0.0044 | 0.4420 ± 0.0042 | 0.4452 ± 0.0027 |
| 0.3291 | 0.2260 | 0.3029 | 0.3621 ± 0.0086 | 0.3603 ± 0.0081 | 0.3583 ± 0.0041 | 0.3596 ± 0.0051 | 0.3621 ± 0.0057 |
| 0.5 | 0.1473 | 0.2158 | 0.2584 ± 0.0062 | 0.2529 ± 0.0075 | 0.2559 ± 0.0046 | 0.2576 ± 0.0058 | 0.2559 ± 0.0059 |
| 0.6582 | 0.1095 | 0.1586 | 0.1926 ± 0.0137 | 0.1869 ± 0.0076 | 0.1873 ± 0.0049 | 0.1860 ± 0.0072 | 0.1865 ± 0.0047 |
| 1 | 0.0566 | 0.0836 | 0.0925 ± 0.0037 | 0.0900 ± 0.0038 | 0.0947 ± 0.0021 | 0.0908 ± 0.0042 | 0.0903 ± 0.0014 |
| 1.316 | 0.0251 | 0.0376 | 0.0493 ± 0.0010 | 0.0483 ± 0.0025 | 0.0485 ± 0.0017 | 0.0474 ± 0.0009 | 0.0485 ± 0.0022 |
| 2 | 0.0063 | 0.0136 | 0.0151 ± 0.0010 | 0.0150 ± 0.0008 | 0.0151 ± 0.0006 | 0.0145 ± 0.0010 | 0.0144 ± 0.0008 |
| 5 | 0.0013 | 0.0070 | 0.0072 ± 0.0014 | 0.0060 ± 0.0010 | 0.0067 ± 0.0007 | 0.0064 ± 0.0010 | 0.0065 ± 0.0008 |
| 10 | 0.0013 | 0.0052 | 0.0051 ± 0.0009 | 0.0047 ± 0.0008 | 0.0052 ± 0.0007 | 0.0047 ± 0.0004 | 0.0049 ± 0.0007 |

The teacher column is a single model, so it has no std.

#### Analysis
* **A 2-RecFlow student needs very little capacity.** Sinkhorn Δ is flat from width 256 down to width 16 (0.142–0.146), and no width differs from width 256 (all *p* ≥ 0.35). The same holds blur by blur: at every blur the means of all five widths lie within about one std of each other. A 0.6k-parameter student matches a 70k-parameter one, about **110× fewer parameters**. In Experiment # 4, 1-RecFlow lost quality from width 256 to 32 (0.102 → 0.162, not significant with 5 runs). Here 2-RecFlow shows no trend at all, down to a width half the smallest one tested there. Within this setup, the hypothesis holds: the reflowed velocity field is much easier to approximate.
* **But every student is worse than its teacher.** All 25 students lie between 0.137 and 0.155, against 0.082 for the teacher, including the width-256 students with the teacher's own architecture. Since the curve is flat, this gap is **not a capacity problem**. It comes from the reflow step itself: the teacher's couplings are not perfectly straight, so their straight-line interpolations still cross, and the student learns an averaged field. The size of the drop (+75%) matches the 2-RecFlow drop in Experiment # 3 (+80%). This also answers one of the open questions in the overview (point 4): hidden dim 128 was not the cause of the 2-RecFlow degradation in Experiment # 3.
* **The gap is at fine scales only.** At blur ≤ 0.2 the students are about 0.05–0.08 above the teacher. At blur ≥ 2 they are within 0.002 of it, and at blur 5 and 10 they are equal or slightly better. The students keep the global layout of the wells (mean, spread, mass per well) and lose local detail, which fits an averaged, smoothed velocity field.
* **Test MSE and Sinkhorn disagree again.** The student test MSE is flat from width 256 to 32 and then rises by about 25–30% at width 16 (0.0123), while Sinkhorn does not change. As in Experiment # 4, the training loss is not a good proxy for sample quality.
* **2-RecFlow is much more consistent between runs.** The std of Sinkhorn Δ is 0.003–0.007, against 0.023–0.060 for 1-RecFlow in Experiment # 4. With a fixed teacher, the students differ only in initialisation and shuffling; the 1-RecFlow runs also differ in what they learn from random (prior, data) pairs. Most of the run-to-run noise in Experiment # 4 therefore comes from 1-RecFlow training itself. Note that the two *p*-value columns compare spreads of different kinds.
* **The reflow pays off in speed.** `dopri8` is 2–6× faster than 1-RecFlow at the same width (17–44 s against 44–135 s), and 2.6× faster than the teacher even at the same width (44 s against 115 s). The smallest students are the fastest. This shows the learned trajectories are straighter.
* **Implication for the next experiments.** A small student is enough, so capacity is not the problem to solve; the gap between student and teacher (the reflow floor) is. PeRFlow-style segmentation targets exactly that: within a short time segment the couplings cross less. The next step is to check whether segmenting brings the students closer to the teacher's 0.082, and how small the per-segment students can then be. This is also encouraging for low-rank FTT students.
* **Caveats.**
  * One teacher only. A different 1-RecFlow run might move the floor.
  * Depth 2 and $d = 8$ only. $d = 16$ and $32$ are still to be run.
  * Width 16 is the smallest width tested, so the point where students finally break down is not known yet.
  * Trajectory straightness was not measured directly. The `dopri8` speed-up is indirect evidence. A direct metric such as Liu et al.'s $\mathbb E\,\lVert (x_1 - x_0) - v(x_t, t)\rVert^2$ is not implemented yet.
* **Operational note.** All 25 inference runs deadlocked while saving the inference figure, always after the Sinkhorn results were logged, and were killed by a watchdog. The script's summary therefore reports 0/25 successful runs, but all 25 students have complete Sinkhorn results.

___
### Experiment # 6
**Many-well d/d for d ∈ {4, 8, 16}: how does the number of inference (ODE) steps affect sample quality, for 1-RecFlow and 2-RecFlow?**

**Question.** Experiments # 1–# 5 all used 1000 time points. Euler with 1000 steps, `rk4` and `dopri8` gave the same quality (overview, point 3), so 1000 steps is clearly more than needed. But how few steps are enough? The selling point of reflow is that straighter trajectories can be integrated with **few** steps. Does 2-RecFlow reach its best quality with fewer Euler steps than 1-RecFlow, and below how many steps does it beat 1-RecFlow?

**Design.**
* **Steps:** Euler with $N \in \{2, 4, 8, \dots, 1024\}$ steps (`--n-time-points N+1`, uniform grid on $[0, 1]$), plus one `dopri8` run (1000 time points, adaptive) as the converged reference. The number of generated samples stays at 200,000.
* **Data:** many-well with total dim = many-well dim = $d$, for $d \in \{4, 8, 16\}$ ($2^{d/2}$ wells: 4, 16 and 256).
* **Models per $d$** (all `VelocityFieldRegressionNet`, width 256, depth 2: the best configuration from Experiment # 4):
  * **1-RecFlow:** $d = 8$ reuses the Experiment # 5 teacher (the median of the five Experiment # 4 runs). $d = 4$ and $d = 16$: one new training run each.
  * **2-RecFlow:** a student of the same architecture, trained with the fixed-teacher mode of `vt_trainer.py` on the 1-RecFlow model's `dopri8` couplings (as in Experiment # 5). $d = 8$ reuses the median width-256 student of Experiment # 5. $d = 4$ and $d = 16$: one new training run each.
* The same model is evaluated at every step count, so the step count is the only thing that changes along a column.

**Setup**
* Data snapshots (`data-snapshots/experimental/`):
  * $d = 4$: `data_snapshot_many_well_data_dim_4_many_well_dim_4_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-12-26T19:05:31.422669.pkl` (new)
  * $d = 8$: `data_snapshot_many_well_data_dim_8_many_well_dim_8_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-11-18T20:31:13.605688.pkl` (same as Experiments # 3–# 5)
  * $d = 16$: `data_snapshot_many_well_data_dim_16_many_well_dim_16_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-12-26T19:05:52.357135.pkl` (new)
* Models:
  * $d = 8$: teacher and student as in Experiment # 5 (`..._timestamp_2026-11-26T15:01:07.764511.pkl` and `models/experimental/smaller_student_teacher_w256_d2/..._student_reflows_1_..._timestamp_2026-12-13T15:46:54.653706.pkl`)
  * $d = 4$ and $d = 16$: `models/experimental/inference_steps/d{4,16}/1rf/` and `.../2rf/`, with the cached teacher couplings in `models/experimental/inference_steps/d{4,16}/teacher_couplings_dopri8.pkl`
* Training: same as Experiments # 4 and # 5 (Adam, lr 1e-3, batch size 2048, 200 epochs, λ = 1e-3), global trajectory model, Gaussian prior. Teacher couplings: `dopri8`, 500,000 train and 200,000 test pairs.
* Inference: 200,000 samples, seed 42, new flag `--skip-figures` (see below). Sinkhorn protocol as in the overview (15 blurs, 5 repeats of 10,000-sample subsets).
* **Reported uncertainty is between Sinkhorn repeats of one model** (as in Experiments # 1–# 3), not between training runs (as in Experiments # 4 and # 5). The ± below is the std over the 5 repeats, averaged over the 7 blurs ≤ 0.2.
* Code changes (`ttflow/inference/inference_and_evaluation.py`):
  * `--skip-figures`: skips both inference figures (this also avoids the figure-saving deadlock of Experiment # 5) and keeps only the ODE endpoint instead of the full trajectory, so memory does not grow with the step count. For fixed-grid solvers the full grid is still stepped through (`grid_constructor`). Checked: the endpoint-only samples are bit-identical to the full-trajectory ones for `euler`, `rk4` and `dopri8`.
  * The run summary also prints the number of solver steps.
* Script: `scripts/experiment_inference_steps.sh` (trains the missing models, then runs all inference; settings `DIMS`, `STEPS`, `SKIP_TRAINING`)
* Source of results (training and inference): `logs/experiment_inference_steps_2026-12-26T19-23-34.log`. All 66 inference runs finished successfully.

#### Sinkhorn Δ vs number of Euler steps

Sinkhorn Δ = generated–real minus real–real, averaged over blur ≤ 0.2 (7 blurs); lower is better. **Bold** = the better of 1-RF and 2-RF at that $d$ and step count (not always significant, see the analysis).

| Euler steps | d=4 1-RF | d=4 2-RF | d=8 1-RF | d=8 2-RF | d=16 1-RF | d=16 2-RF |
|---|---|---|---|---|---|---|
| 2 | 1.034 ± 0.023 | **0.060 ± 0.002** | 1.650 ± 0.036 | **0.227 ± 0.007** | 2.606 ± 0.045 | **0.754 ± 0.017** |
| 4 | 0.386 ± 0.021 | **0.049 ± 0.003** | 0.529 ± 0.027 | **0.187 ± 0.008** | 0.922 ± 0.033 | **0.675 ± 0.018** |
| 8 | 0.133 ± 0.018 | **0.043 ± 0.004** | 0.173 ± 0.021 | **0.164 ± 0.009** | **0.385 ± 0.030** | 0.644 ± 0.017 |
| 16 | 0.058 ± 0.016 | **0.041 ± 0.005** | **0.077 ± 0.016** | 0.157 ± 0.009 | **0.261 ± 0.020** | 0.617 ± 0.013 |
| 32 | **0.022 ± 0.010** | 0.042 ± 0.007 | **0.063 ± 0.016** | 0.152 ± 0.013 | **0.240 ± 0.022** | 0.613 ± 0.016 |
| 64 | **0.014 ± 0.007** | 0.043 ± 0.006 | **0.065 ± 0.011** | 0.152 ± 0.009 | **0.247 ± 0.015** | 0.613 ± 0.015 |
| 128 | **0.013 ± 0.008** | 0.040 ± 0.007 | **0.070 ± 0.016** | 0.152 ± 0.013 | **0.260 ± 0.022** | 0.606 ± 0.016 |
| 256 | **0.009 ± 0.006** | 0.042 ± 0.007 | **0.076 ± 0.016** | 0.149 ± 0.009 | **0.259 ± 0.013** | 0.610 ± 0.018 |
| 512 | **0.008 ± 0.006** | 0.040 ± 0.007 | **0.078 ± 0.018** | 0.147 ± 0.012 | **0.274 ± 0.017** | 0.605 ± 0.018 |
| 1024 | **0.007 ± 0.005** | 0.042 ± 0.007 | **0.082 ± 0.016** | 0.150 ± 0.011 | **0.275 ± 0.019** | 0.613 ± 0.019 |
| `dopri8` (adaptive) | **0.008 ± 0.006** | 0.041 ± 0.008 | **0.082 ± 0.018** | 0.148 ± 0.009 | **0.274 ± 0.020** | 0.612 ± 0.018 |

#### Summary

*p* = Welch t-test from the mean and std of the 5 Sinkhorn repeats (approximate, see caveats). "Steps to converge" = smallest $N$ from which every larger $N$ stays within ±0.01 of the `dopri8` value.

| $d$ (wells) | 1-RF Δ (`dopri8`) | 2-RF Δ (`dopri8`) | *p* 1-RF vs 2-RF | 1-RF steps to converge | 2-RF steps to converge | 2-RF better for | 1-RF best Euler $N$ (Δ) | `dopri8` time 1-RF / 2-RF (s) |
|---|---|---|---|---|---|---|---|---|
| 4 (4) | 0.008 | 0.041 | 1e-4 | 64 | 4 | $N \le 8$ (16: *p* = 0.07) | 1024 (0.007) | 80 / 23 (3.4×) |
| 8 (16) | 0.082 | 0.148 | 5e-4 | 256 (16 within 10%) | 16 | $N \le 4$ (8: *p* = 0.44) | 32 (0.063, *p* = 0.12 vs `dopri8`) | 82 / 28 (2.9×) |
| 16 (256) | 0.274 | 0.612 | 3e-9 | 512 (16 within 10%) | 16 | $N \le 4$ | 32 (0.240, *p* = 0.03 vs `dopri8`) | 100 / 37 (2.7×) |

#### Inference time (s), 200,000 samples

| Euler steps | d=4 1-RF | d=4 2-RF | d=8 1-RF | d=8 2-RF | d=16 1-RF | d=16 2-RF |
|---|---|---|---|---|---|---|
| 2 | 0.21 | 0.18 | 0.18 | 0.18 | 0.17 | 0.17 |
| 4 | 0.20 | 0.19 | 0.20 | 0.19 | 0.19 | 0.19 |
| 8 | 0.24 | 0.23 | 0.25 | 0.23 | 0.23 | 0.23 |
| 16 | 0.32 | 0.30 | 0.32 | 0.30 | 0.32 | 0.30 |
| 32 | 0.49 | 0.44 | 0.49 | 0.44 | 0.49 | 0.44 |
| 64 | 0.82 | 0.72 | 0.82 | 0.74 | 0.83 | 0.75 |
| 128 | 1.48 | 1.30 | 1.51 | 1.32 | 1.52 | 1.36 |
| 256 | 2.88 | 2.53 | 2.87 | 2.49 | 2.91 | 2.67 |
| 512 | 5.43 | 4.75 | 5.57 | 4.83 | 5.71 | 5.02 |
| 1024 | 10.88 | 9.44 | 11.03 | 9.62 | 11.29 | 9.97 |
| `dopri8` (adaptive) | 80.35 | 23.32 | 82.31 | 28.37 | 100.25 | 37.32 |

Euler time depends only on the step count. The `dopri8` row is the adaptive reference.

#### Analysis
* **2-RecFlow converges in far fewer steps.** Its Sinkhorn Δ is within 0.01 of its `dopri8` value from 4 Euler steps ($d = 4$) or 16 Euler steps ($d = 8$, 16). 1-RecFlow needs 64 steps at $d = 4$; at $d = 8$ and 16 it gets close (within 10%) at 16 steps, but its curve keeps moving until 256–512 steps. At 2 steps the difference is dramatic: 1-RecFlow is useless (Δ 1.0–2.6), while 2-RecFlow is already near its plateau at $d = 4$ (0.060 vs 0.041) and at $d = 8$ (0.227 vs 0.148). This is the clearest evidence so far that the reflow straightens the trajectories.
* **But 2-RecFlow converges to a worse plateau.** At every $d$ the converged 2-RecFlow quality is much worse than 1-RecFlow (0.041 vs 0.008, 0.148 vs 0.082, 0.612 vs 0.274; all *p* ≤ 5e-4). The gap grows with dimension: +0.03, +0.07, +0.34. This is the same reflow floor as in Experiments # 3 and # 5, and at $d = 16$ it dominates.
* **The crossover moves to fewer steps as $d$ grows.** 2-RecFlow is better only with very few steps: up to 8 steps at $d = 4$, up to 4 steps at $d = 8$ and $d = 16$. With 16 or more steps, 1-RecFlow wins everywhere ($d = 4$ at 16 steps is not significant, *p* = 0.07). Because Euler is cheap here (0.3 s for 16 steps, 11 s for 1024), the practical recommendation with these models is **1-RecFlow with 16–64 Euler steps**. 2-RecFlow is only worth it if the step budget is 2–4.
* **Good quality needs about 16–64 Euler steps for 1-RecFlow, not 1000.** At $d = 8$ and 16, 32 steps is already as good as `dopri8` (or better, next point), at 1/160–1/200 of the `dopri8` time. At $d = 4$, 64 steps is within 0.006 of `dopri8`.
* **1-RecFlow is not monotone in the step count at $d = 8$ and 16.** Δ is lowest around 32 steps (0.063 and 0.240) and rises again towards the `dopri8` value (0.082 and 0.274) as the solve gets more accurate. The drop is significant at $d = 16$ (*p* = 0.03) but not at $d = 8$ (*p* = 0.12). A possible reading is that the Euler discretisation error partly cancels the model error, for example by pulling mass that the model leaves between wells back towards the well centres. This was not checked (no figures in this experiment). At $d = 4$, where the model error is small, the curve is monotone.
* **`dopri8` confirms the straightening.** With the same architecture, `dopri8` is 2.7–3.4× faster on the 2-RecFlow model, so the adaptive solver needs about 3× fewer steps. Euler time depends only on the step count (about 0.01 s per step for 200,000 samples).
* **Consistency with earlier experiments.** The $d = 8$ `dopri8` values (1-RF 0.082, 2-RF 0.148) match those reported for the same models in Experiments # 4 and # 5 (0.082 and 0.147).
* **Implication for Experiment # 7 (FTT student).** A 2-RecFlow student is only useful for 1–4 step sampling, and should then be compared with 1-RecFlow at the same step count. To be useful with more steps, the reflow floor has to come down first (segmentation).
* **Caveats.**
  * **One trained model per $(d, \text{RecFlow level})$.** Experiment # 4 showed a large run-to-run spread for 1-RecFlow (std 0.047 at width 256, $d = 8$), so the 1-RF vs 2-RF gap at a given $d$ could move with a different run. The trends along the step axis are within one model and are more reliable.
  * The *p*-values use the std of the 5 Sinkhorn repeats averaged over blurs, not a per-blur test, and the repeats share the same 200,000 generated samples. They measure evaluation noise only.
  * Width 256 and depth 2 were chosen at $d = 8$ (Experiment # 4). They may be too small for $d = 16$ (256 wells), which would explain part of the large Δ there for both models.
  * Only Euler on a uniform grid was swept. A non-uniform grid or `rk4` with few steps might move the crossover.

___
### Experiment # 7 (planned)
**FTT as the $v_t$ approximator during reflow, with temporal segmentation (NN teacher → FTT student)**

> Renumbered from Experiment # 4, then from # 6 when the inference-steps study became Experiment # 6. The NN teacher → smaller NN student version of the same segmentation idea comes first, as Experiment # 5 (see [WORK_PLAN.md](WORK_PLAN.md)); its best NN student is the baseline here. Experiment # 4 is now the width and depth study of the regression NN.

#### Motivation
Experiment # 3 (many-well, total dim 8, many-well dim 8) shows that the reflow step with the regression NN gives degenerate results. 2-RecFlow is worse than 1-RecFlow both visually (see the inference figures) and in Sinkhorn divergence: the average Sinkhorn Δ grows from 0.081–0.088 to 0.149–0.153 (+80%), and it is significantly worse at 14–15 of 15 blur values for every solver. Experiment # 2 shows the same trend, more weakly (+30%).

Experiment # 7 therefore tests a different approximator for $v_t$ during the reflow process: a **functional tensor train (FTT)** instead of the NN.

#### Inspiration
- **PeRFlow** ([Yan et al., 2024](https://arxiv.org/abs/2405.07510)): splits the time interval into $K$ segments $0 = t_0 < t_1 < \dots < t_K = 1$ and performs the reflow (straightening) separately inside each segment, using a pretrained flow as the teacher.
- **Tensor Train Diffusion** ([Gruhlke et al., 2026](https://arxiv.org/abs/2607.06841)): discretizes time into $N$ steps and fits a separate FTT $\hat V_n$ for each time step, solving backward in time. The TT ranks adapt over time (they shrink as the distribution approaches the Gaussian prior).
- **NN → TT distillation script** ([`distill_nn_to_tt.py`](https://github.com/mbaddar1/TT-flow-matching-meigel/blob/main/experiments/distill_nn_to_tt.py), by my supervisor): trains an NN velocity field, then fits a TT velocity field to the NN's predictions $v_{NN}(z, t)$ (teacher → student distillation), and compares it with a TT trained directly with flow matching. It fits one TT over the whole time interval $[0, 1]$.

**The shared idea is temporal segmentation.** Both PeRFlow and Tensor Train Diffusion avoid fitting one function over the whole time interval: they split time into pieces and fit a simpler approximator on each piece. This looks like a way to control how complex the trajectory approximation has to be. Each segment only has to represent a short, nearly straight part of the flow, which should need a lower TT rank and polynomial degree than one global $v(x, t)$.

#### Plan
1. **Dataset:** many-well, total dim 8, many-well dim 8 (same data snapshot as Experiment # 3), so the results compare directly.
2. **Teacher:** the 1-RecFlow NN from Experiment # 3.
3. **Reflow targets:** generate couplings $(x_0, \hat x_1)$ with the teacher, then split $[0, 1]$ into $K$ segments and get the segment endpoints $(x_{t_k}, x_{t_{k+1}})$ from the teacher trajectories, as in PeRFlow.
4. **Students:** fit one FTT $v_k(x_t, t)$ per segment on the straight-line targets inside that segment.
5. **Baseline:** the 2-RecFlow NN from Experiment # 3 (a single global NN trained on the same reflow couplings).
6. **Sweeps:** number of segments $K$ (including $K = 1$, a single global FTT as in the distillation script), TT rank, and polynomial degree.

#### Evaluation
- Sinkhorn Δ over the same blur range as Experiments # 1–3, on the 200,000 eval samples
- Inference figures and trajectory plots, to check mode coverage and mass between wells
- Inference time for `euler`, `rk4` and `dopri8` (straighter flows should make `dopri8` faster)
- Model size (number of parameters) and training time, FTT vs NN

**Success criterion:** the FTT reflow model has a lower Sinkhorn Δ than the 2-RecFlow NN (ideally close to 1-RecFlow), while keeping the `dopri8` speed-up from reflow.

#### Results
_TODO_
