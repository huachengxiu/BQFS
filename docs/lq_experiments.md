# BQFS-LQ

CPU-only research code for the two linear-quadratic control studies accompanying **Bayesian-Regularized Q-Flow for Continuous-Time Score-Based Reinforcement Learning**, by Chengxiu Hua, Yu Zhang and Yushun Tang.

The experiments require only NumPy and Matplotlib. MuJoCo, PyTorch and a GPU are not required.

## Experiments

| Manuscript study | Code directory | Algorithms | State propagation | Main reward metric |
| --- | --- | --- | --- | --- |
| Comparison under uniform and irregular sampling | [`comparison_uniform_irregular`](../comparison_uniform_irregular/README.md) | QFS, BQFS, CQSM | One Euler–Maruyama step per decision | Cumulative physical-time average reward during training |
| Controlled holding-time sensitivity study | [`controlled_holding_time`](../controlled_holding_time/README.md) | QFS, BQFS | Exact held-action state transition | Independent evaluation of the final learned policy with its parameters fixed |

The two studies use the same scalar stochastic LQ task but have different protocols. Their rewards should be interpreted separately. The original uniform/irregular comparison is not mean-matched and uses different algorithm seeds. The controlled study uses five equal-mean holding-time laws and paired random streams.

## Installation

Use **64-bit Python 3.11 or 3.12**. In a terminal at the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements-lq.txt
```

The copy of `requirements.txt` inside `controlled_holding_time` is retained because the controlled experiment includes it in the recorded source-code hashes. The root LQ dependency file is now named `requirements-lq.txt`.

## Short verification

```bash
python run_smoke_checks.py
```

This runs 17 unit tests, a short legacy comparison, its sample-SD reporting check, and two short controlled-study jobs. Temporary outputs are removed afterward. These checks exercise the software pipeline; they do not rerun the full paper experiments or establish the paper's performance results.

To run the test suites separately, use separate Python invocations:

```bash
python -m unittest discover -s comparison_uniform_irregular -p "test_*.py" -v
python -m unittest discover -s controlled_holding_time -p "test_*.py" -v
```

## Run the original comparison

```bash
python comparison_uniform_irregular/lq_qfs_dcs_cqsm.py --mode both --no-plot --output-dir outputs/comparison_uniform_irregular
python comparison_uniform_irregular/report_results.py --input-dir outputs/comparison_uniform_irregular
```

The first command uses the full default physical horizon of 10000, five seeds, base interval 0.1, fixed action temperature 0.1 and uncertainty floor 0.2. `both` selects `uniform` and `irregular_fixed_lambda`. Do not replace it with the compatibility mode `irregular`, which changes the action temperature.

The training runner is preserved byte for byte. Its historical summary includes population SD and variance. For the corrected paper reporting, the separate helper computes **sample SD (`ddof=1`)** from the raw curves, writes JSON/CSV and plots the corresponding bands. It never overwrites the raw results. A single seed has no estimable sample SD and is reported as `null`.

See the [comparison protocol](../comparison_uniform_irregular/README.md) for all settings, the six-bin time distribution and seed construction.

## Run the controlled study

Inspect the frozen protocol without training:

```bash
python controlled_holding_time/run_experiments.py --describe-only
```

Run all 50 jobs: two algorithms, five holding-time laws and five seeds:

```bash
python controlled_holding_time/run_experiments.py --output-dir outputs/controlled_holding_time --workers 4
```

Resume by rerunning the same command with `--resume`. Regenerate the summaries without training:

```bash
python controlled_holding_time/summarize.py --output-dir outputs/controlled_holding_time
```

Use a new output directory if changing the protocol or core source files. The controlled experiment saves a manifest, per-run diagnostics, parameter checkpoints, independent policy evaluations and reports. Full runs may take appreciable CPU time; worker count controls parallel training jobs.

See the [controlled protocol](../controlled_holding_time/README.md) for all five distributions, exact state propagation, reward integration, evaluation windows and failure handling.

## Interpreting the controlled metrics

- Evaluation uses the final learned policy. Its parameters stay fixed during new evaluation rollouts, while states and sampled actions continue to change.
- The matched law is the same holding-time distribution used for training, sampled with separate evaluation streams. A common-uniform evaluation is also saved.
- Q-function and action-gradient MSE are measured against the analytic continuous-time optimum on a fixed grid. They include policy and finite-holding-time mismatch and are not pure current-policy critic errors.
- The uncertainty floor is 0.2 and `sigma_A=5`, giving `z >= 0.0032`. In the completed paper runs, the floor was active throughout; those results assess fixed-floor regularization and do not isolate benefits from online uncertainty adaptation.

The `rare_long` scheme is a finite mixture, abbreviated **RLI** when short plot labels are needed. It is not a power-law heavy-tailed distribution.

## Provenance and scope

[`docs/source_provenance.json`](source_provenance.json) records the original relative file names, source hashes and controlled-study configuration. All four core files in the controlled study match the manifest of the completed paper experiments. The original comparison runner is unchanged; publication reporting is provided separately.

Raw result directories, manuscript sources, editorial documents, local machine metadata and credentials are outside this repository. The code can regenerate results using the documented protocols.
