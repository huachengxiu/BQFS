# Controlled holding-time sensitivity study

This directory reproduces the controlled linear-quadratic (LQ) study in **Bayesian-Regularized Q-Flow for Continuous-Time Score-Based Reinforcement Learning**. It compares BQFS and QFS across five holding-time distributions with the same mean, measuring reward, Q-function reference error, and action-gradient reference error.

The implementation is CPU-only and self-contained. It does not require PyTorch, MuJoCo, a GPU, or the original research project. Use **64-bit Python 3.11 or 3.12** with the pinned dependencies:

```text
numpy==1.26.4
matplotlib==3.8.4
```

## Install and check the protocol

From the repository root, enter this directory. The following commands assume that `python` is the interpreter for your activated virtual environment:

```bash
cd controlled_holding_time
python -m pip install -r requirements.txt
python -m unittest discover -v
python run_experiments.py --describe-only
```

There are **13 unit tests** covering the analytic reference and HJB residual, state-transition moments, reward integrals, reference-error measurements, sampling laws, checkpoint rules, and reporting integrity. Reporting tests use explicitly artificial fixtures, and the training-failure test mocks the training function. These tests do not reproduce the full experiments.

`--describe-only` prints the complete protocol and configuration hash without training or creating a results directory. Keep this directory's `requirements.txt` even if you install a common environment for both studies: it is included in the source-hash calculation.

## Short smoke check

Before a full run, exercise the training and evaluation output pipeline with two short jobs:

```bash
python run_experiments.py --schemes uniform --algorithms BQFS QFS --seeds 0 --total-time 1 --checkpoints 3 --eval-snapshots 1 --eval-episodes 1 --eval-horizon 0.2 --eval-burn-in 0 --workers 1 --no-summary --output-dir results_smoke
```

This command deliberately reduces the training and evaluation budgets and skips plotting. **Its outputs are pipeline checks, not paper results.** Inspect each job's `run.json` for `status: completed`. Unit tests and this short smoke check are the publication-preparation checks; a full paper-budget rerun is a separate operation.

## Reproduce the full controlled study

```bash
python run_experiments.py --output-dir results_controlled --workers 4
```

The default protocol runs **BQFS/QFS × five distributions × five seeds = 50 independent training jobs**. It uses a physical training horizon of 10000, base interval 0.1, seeds 0–4, and 101 requested parameter checkpoints. Each algorithm is trained separately under each holding-time distribution. The worker count controls independent parallel jobs; use `--workers 1` on a resource-constrained computer.

Completed runs are automatically summarized and plotted. To resume the same protocol after interruption:

```bash
python run_experiments.py --output-dir results_controlled --workers 4 --resume
```

Resume skips completed jobs with intact outputs and reruns failed or interrupted jobs from the beginning. It does not resume within an individual trajectory. The protocol hash includes the scientific configuration, selected algorithms/distributions/seeds, and source hashes. Changing any of these requires a **new output directory**.

To regenerate reports without training:

```bash
python summarize.py --output-dir results_controlled
```

To run only BQFS, use a separate directory:

```bash
python run_experiments.py --algorithms BQFS --output-dir results_bqfs_only --workers 4
```

## Holding-time distributions

Let `s = u / 0.1`, where `u` is the holding time. Ordinary intervals lie on a 0.02-unit time grid. Each distribution has mean holding time 0.1.

| Scheme ID | Distribution of `s` |
| --- | --- |
| `uniform` | Constant 1 |
| `mild_irregular` | Discrete uniform on {0.8, 1.0, 1.2} |
| `highly_irregular` | Discrete uniform on {0.2, 0.4, ..., 1.8} |
| `short_time_dominant` | 0.2 with probability 0.8; 4.2 with probability 0.2 |
| `rare_long` | 0.8 with probability 0.95; discrete uniform on {3.0, 3.2, ..., 6.6} otherwise |

`rare_long` (RLI in the paper figure) is a finite mixture with occasional long intervals, not a power-law tail. Short-time-dominant sampling includes compensating long intervals to maintain the common mean. Its effect cannot be attributed solely to short intervals.

Training has a fixed physical-time budget and one continuing trajectory. The final interval is truncated to the remaining budget, potentially making it shorter than the distribution's ordinary minimum. The budget cutoff is not treated as an MDP terminal state: bootstrapping continues. Requested and realized sampling statistics are saved.

## Model and learning settings

The fixed scalar LQ parameters are `A=-1`, `B=C=0`, `D=1`, `M=N=P'=2`, `R=P=1`, `beta=1`, and `lambda=0.1`. Each algorithm has two quadratic critics with coefficient order

```text
[x^2/2, x, a^2/2, a, x*a, 1]
```

and score `-exp(v0)*a + v1*x + v2`. At each decision, an action is drawn from the score's conditional stationary Gaussian and held constant for that interval.

The state uses the exact conditional held-action transition:

```text
x_next = exp(-u)*x + a*sqrt((1-exp(-2*u))/2)*xi
```

where `xi` is standard normal. Exactness concerns this held-action state transition, not the complete continuous-action diffusion policy dynamics.

QFS normalizes the continuation increment by `u`. BQFS uses `(1 + u/(u*u + z))` times that increment, with

```text
disagreement = 0.5 * abs(Q1(x,a) - Q2(x,a))
EMA = 0.98 * EMA + 0.02 * disagreement
sigma = max(EMA, 0.2)
z = 2 * sigma**2 / 5**2
```

The EMA is initialized at 0.2. Thus `z >= 0.0032`, with no upper clipping of `z`. This is the **LQ** uncertainty rule; it should not be substituted for the separate MuJoCo implementation's batch/target-critic rule.

Both algorithms use `tau=0.05`, base critic and actor learning rates 0.01, and the same decision-count schedule `1/max(1,sqrt(log(step+1)))`. They share these fixed stabilization settings:

| Quantity | Bound |
| --- | --- |
| Critic and actor gradient components | [-20, 20] |
| Actor score target | [-100, 100] |
| Critic coefficients | [-10000, 10000] |
| Score log-precision parameter `v0` | [-10, 10] |
| Score linear parameters `v1`, `v2` | [-50, 50] |

States and actions are not hard-clipped. Non-finite values or overflow mark a run as failed; they are not replaced by finite values. Activation counts for the uncertainty floor and stabilization bounds are recorded.

Within a distribution and training seed, algorithms share initialization, holding-time draws, and Gaussian innovations. Separate random streams are used for initialization, time sampling, actions, state noise, and evaluation. Algorithm names and worker-completion order do not change these streams. Resulting states and actions can differ because the learned policies differ.

## Reward and reference errors

The running reward is `r(x,a)=-(x*x + x*a + a*a + x + 2*a)`. Reported reward does not include the score regularization term and is not discounted Q-value.

**Primary reward:** freeze the final learned policy and evaluate it on independent episodes under its matched holding-time law. Each condition uses 20 episodes, starting at `x=0`, with a 5-unit warm-up and a 20-unit scoring window. Reward uses analytically integrated conditional expected running rewards divided by scoring time. This estimator is not an exact integral observed along a single stochastic sample path.

The same frozen policy is also tested under a common uniform law. Matched and common-uniform conditions use separate evaluation streams, including when the training law is uniform. Parameters are not updated during evaluation; actions still depend on the current state and are sampled stochastically.

**Q-reference MSE and action-gradient reference MSE:** compare the average of the two critics, and its action derivative, with the analytic continuous-time optimum on a fixed 41×41 state–action grid over [-2,2]². These reference errors include policy and finite-holding-time mismatch. They are not pure critic estimation errors for the currently executed policy, and the action-gradient metric is not actor score error. The analytic solution is used only for evaluation, not in the learning target or parameter updates.

The final checkpoint is primary; the best observed model is not selected. Five frozen-policy evaluations in the last 20% of training provide a prespecified late-window diagnostic. Reference errors are available at all 101 requested parameter checkpoints. Snapshots use the first completed update at or after the requested time and also record the actual time.

Evaluation episodes and checkpoints are averaged within a training seed. The unit of replication is a **training seed**; means and sample standard deviations (`ddof=1`) are then computed across seeds. Missing or failed jobs are explicitly reported, and a single seed does not receive an artificial standard deviation.

Training curves additionally contain the cumulative training reward. `legacy_average_reward` stores the left-endpoint reward approximation for diagnostic comparison. Neither is interchangeable with final frozen-policy reward.

## Outputs and reproducibility

`manifest.json` records the full protocol, distributions, source SHA-256 values, configuration hash, and runtime environment. A job is stored in:

```text
runs/<scheme>/<algorithm>/seed_<n>/
  run.json
  trace.npz
  evaluation.npz
```

- `run.json`: status, failure details, physical time, decision count, elapsed wall time, sampling statistics, and stabilization diagnostics.
- `trace.npz`: requested/actual checkpoint times, training rewards, twin-critic and score parameters, reference errors, and validity flags.
- `evaluation.npz`: episode-level frozen-policy rewards, step counts, scoring times, and checkpoint indices.

NPZ files contain ordinary NumPy arrays and can be opened using `np.load(path, allow_pickle=False)`.

The `reports/` directory includes:

| File | Contents |
| --- | --- |
| `final_metrics.png` / `.pdf` | Final matched-law frozen-policy reward and both reference errors |
| `training_curves.png` / `.pdf` | Cumulative training reward and reference-error curves |
| `per_seed_metrics.csv` | Final and late-window metrics for each seed |
| `summary.csv` / `.json` | Group means, sample standard deviations, and job counts |
| `run_status.csv` | Planned jobs and their completion/integrity status |
| `paired_differences.csv` / `paired_summary.csv` | Paired BQFS-minus-QFS differences |
| `curve_summary.csv` | Requested and actual times, curve means, and effective seed counts |

Keep LF line endings for the hashed core files. The runtime environment is recorded, but bitwise equality across different platforms is not promised.

## Relation to the earlier LQ comparison

The other study in this repository, **Comparison under uniform and irregular sampling**, uses Euler–Maruyama state propagation and cumulative training reward. This controlled study uses exact held-action state propagation, equal-mean sampling laws, paired streams, and independent frozen-policy evaluation. Its reward values should be presented as a separate experiment rather than merged with the earlier comparison.

The study evaluates sensitivity under the specified distributions and fixed training settings. It does not establish robustness to arbitrary discretizations, the `u -> 0` asymptotic regime, or zero-shot generalization to unseen sampling laws. In the completed paper runs, the uncertainty floor was active throughout; those observations concern fixed-floor regularization and do not isolate an additional benefit from online uncertainty adaptation.
