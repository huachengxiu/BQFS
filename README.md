# BQFS

Code for **Bayesian-Regularized Q-Flow for Continuous-Time Score-Based Reinforcement Learning**, by Chengxiu Hua, Yu Zhang and Yushun Tang.

This repository contains the neural control benchmarks for BQFS and QFS, six comparison algorithms, and the two existing linear-quadratic (LQ) studies. The control framework is adapted from [mpnguyen2/ct-rl](https://github.com/mpnguyen2/ct-rl).

## Algorithm organization

Algorithms are selected by name. A registry dispatches them to the training backend that implements their API; time formulation is separate metadata.

| Algorithm | Purpose | Time formulation | Training backend | Implementation |
| --- | --- | --- | --- | --- |
| BQFS | Bayesian-regularized Q-flow | Continuous | `native` | [`algorithms/bqfs.py`](algorithms/bqfs.py) |
| QFS | Q-flow baseline with adaptive time normalization | Continuous | `native` | [`algorithms/qfs.py`](algorithms/qfs.py) |
| q-Learning | Continuous-time baseline | Continuous | `native` | [`algorithms/q_learning.py`](algorithms/q_learning.py) |
| CPPO | Continuous-time PPO baseline | Continuous | `native` | [`algorithms/cppo.py`](algorithms/cppo.py) |
| QSM | Discrete-time score-matching baseline | Discrete | `native` | [`algorithms/qsm.py`](algorithms/qsm.py) |
| PPO | PPO baseline | Discrete | `sb3` | Stable-Baselines3 |
| SAC | SAC baseline | Discrete | `sb3` | Stable-Baselines3 |
| TD3 | TD3 baseline | Discrete | `sb3` | Stable-Baselines3 |

`native` means the project supplies the models, buffers, optimizers and callbacks. Its transition API includes timestamps, but each algorithm decides whether to use them. QSM uses its discrete Bellman update on this backend. `sb3` uses Stable-Baselines3 models, vector environments and callbacks. Both backends share the same command-line entry point, configuration layout and run metadata.

```text
algorithms/             BQFS, QFS and native baselines; algorithm registry
runners/                native/SB3 execution adapters and shared configuration
common/                 buffers, schedules, callbacks and utilities
models/                 actor, critic and diffusion components
environment/            DMC and Trading environments
benchmarks/train.py     unified training entry point
benchmarks/evaluate.py  evaluate saved model weights
benchmarks/hyperparams/ one CSV per algorithm
tests/                  unit and short end-to-end control tests
comparison_uniform_irregular/  existing LQ comparison study
controlled_holding_time/       existing LQ holding-time study
```

## Install control benchmarks

Use Python **3.10** for the tested MuJoCo 2.3.6 / dm-control 1.0.10 combination. From the repository root:

```bash
conda create -n bqfs python=3.10 -y
conda activate bqfs
python -m pip install -r requirements.txt
```

The requirement file pins the direct dependencies used for local validation. For CUDA, install the corresponding PyTorch 2.7.1 build for your machine before installing the remaining requirements. For training without rendering on a headless server:

```bash
export MUJOCO_GL=disable
export MPLBACKEND=Agg
```

For LQ-only use, the existing lightweight setup remains available in [`requirements-lq.txt`](requirements-lq.txt), using Python 3.11 or 3.12. See the [LQ experiment guide](docs/lq_experiments.md).

## Train

List the algorithms and their backends:

```bash
python -m benchmarks.train --list-algorithms
```

Run BQFS with its `top` CSV configuration:

```bash
python -m benchmarks.train --algo bqfs --env-id cheetah-run --seed 0 --device cpu
```

Run QFS or QSM through the same entry point:

```bash
python -m benchmarks.train --algo qfs --env-id walker-run --seed 0
python -m benchmarks.train --algo qsm --env-id cheetah-run --seed 0
```

Run several algorithms sequentially:

```bash
python -m benchmarks.train --algo bqfs,qfs,q_learning,cppo,qsm,ppo,sac,td3 --env-id cheetah-run --seed 0
```

Supported task tables include `cheetah-run`, `walker-run`, `quadruped-run`, `humanoid-walk`, and `trading`. CSV `mode` selects a row such as `top`, `second`, or `third`; it does not select a backend. Default CSVs retain the original irregular-sampling settings and training budgets.

| Option | Meaning |
| --- | --- |
| `--algo` / `--algos` | One algorithm or comma-separated names |
| `--mode`, `--eval-mode` | Training/evaluation CSV row; evaluation defaults to the training row |
| `--seed`, `--device` | Random seed and `auto`, `cpu`, `cuda`, or `mps` device |
| `--total-timesteps` | Override the CSV transition budget |
| `--n-envs` | Override the training vector-environment size |
| `--n-eval-episodes` | Evaluation episode count (Trading quarter selection may override it) |
| `--hyperparams-dir` | Use alternative per-algorithm CSV files |
| `--log-root`, `--save-root` | Default to `outputs/logs` and `outputs/models` |
| `--smoke` | Small networks, 4-step episodes, 32 transitions, early optimizer updates and evaluation |
| `--increment-modeling` | Reward-increment variant for SB3 baselines |

The previous underscore spellings such as `--env_id` and `--total_timesteps` remain accepted. PPO/CPPO complete rollout batches, so the executed transition count can exceed a requested budget.

For Trading, provide the processed NPZ files using `--train-data` and `--eval-data`, or place them under `data/trading/processed_data/`. They are not distributed here. `--eval-range Q3_2025` is the default Trading evaluation selection. The control migration has been validated on DMC; a full Trading run requires those datasets.

## Outputs and evaluation

Each backend writes an algorithm/task/mode/seed/run directory. `run.json` records resolved settings, backend, time formulation, package versions and dataset locations. Logs include `progress.csv`, `progress.json`, TensorBoard events and `eval/evaluations.npz`. Models include periodic checkpoints, `best_model/` and a final model.

Evaluate a model directory containing `run.json`:

```bash
python -m benchmarks.evaluate --run-dir outputs/models/bqfs/cheetah-run/top/seed_0/RUN_DIRECTORY --episodes 10 --device cpu
```

Use `--checkpoint PATH` for a particular checkpoint. Use `--eval-data PATH` when moving a Trading run between machines. Native `.pth` files contain model weights for inference; they do not contain optimizer, replay or adaptive-statistic state for exact training resumption. SB3 files use its `.zip` format; replay buffers are not saved separately by this runner.

For SB3 baselines, fixed gamma uses the inherited conversion `gamma ** (dt / dt_default)`. Native algorithms retain their own time/discount rules. Evaluation returns are sums of environment rewards; they are not automatically normalized by physical duration. Compare algorithms under matching environment and evaluation settings. Diffusion actors retain their original sampler behavior, so the `deterministic` evaluation flag does not imply a fully deterministic diffusion trajectory.

## Verification

Run unit tests and short DMC integrations for all eight algorithms:

```bash
python run_rl_smoke_checks.py
```

Run a short training batch and retain its outputs:

```bash
python -m benchmarks.train --algo bqfs,qfs,q_learning,cppo,qsm,ppo,sac,td3 --smoke --device cpu
```

Run the existing LQ tests and short pipelines:

```bash
python run_smoke_checks.py
```

These are software checks, not full training runs or evidence of convergence or paper performance. The smoke preset deliberately changes network sizes, warm-up, episode length and training budget.

## Existing LQ studies

The two LQ study directories and their source-provenance records are retained. Their protocols and dependencies are separate from the neural DMC benchmarks:

- [Uniform/irregular comparison](comparison_uniform_irregular/README.md)
- [Controlled holding-time study](controlled_holding_time/README.md)
- [Combined LQ installation and reproduction guide](docs/lq_experiments.md)

## Migration and attribution

The native framework, DMC/Trading wrappers and baseline infrastructure derive from [CT-RL](https://github.com/mpnguyen2/ct-rl). PPO, SAC and TD3 use [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

The local source modules `bats_qsm.py` / `BATSQSM` and `ct_qsm_atn.py` / `CTQSMATN` were renamed to `bqfs.py` / `BQFS` and `qfs.py` / `QFS`. Their training-update formulas are preserved. Diffusion support modules now have descriptive filenames. Historical logs, checkpoints, datasets, reports and machine-specific batch launchers are excluded.

The migration also fixes execution plumbing: native network initialization is seeded before model construction, vector replay storage no longer overwrites reset observations, callback frequencies count transitions correctly, late log fields are preserved, and native runs save a final model. Inactive legacy CSV fields are removed instead of silently ignored; supported CPPO boolean/interval settings and SAC policy initialization are parsed explicitly.

[`docs/rl_source_provenance.json`](docs/rl_source_provenance.json) records the source-to-destination mapping and source hashes. Existing LQ provenance remains in [`docs/source_provenance.json`](docs/source_provenance.json).
