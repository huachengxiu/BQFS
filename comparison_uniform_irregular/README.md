# Comparison under uniform and irregular sampling

This directory contains the original scalar LQ comparison of **QFS, BQFS and CQSM**. The training runner, `lq_qfs_dcs_cqsm.py`, is preserved byte for byte. `report_results.py` provides the paper's corrected **sample-standard-deviation** reporting without changing training or raw results.

The filename and the helper name `dcs_z_value` retain a historical name. The regularized algorithm is labelled **BQFS** in the runner and the manuscript.

## Run the paper protocol

Run these commands from the repository root after installing the root `requirements-lq.txt`. The experiment is CPU-only and needs NumPy and Matplotlib; it does not require MuJoCo, PyTorch or a GPU.

```bash
python comparison_uniform_irregular/lq_qfs_dcs_cqsm.py --mode both --dt 0.1 --total-time 10000 --episode-time 0 --lambda-base 0.1 --state-clip inf --action-clip inf --seeds 5 --n-eval 300 --tau 0.05 --critic-lr 0.01 --actor-lr 0.01 --sigma-a 5 --sigma-q-floor 0.2 --seed 0 --no-plot --output-dir outputs/comparison_uniform_irregular
python comparison_uniform_irregular/report_results.py --input-dir outputs/comparison_uniform_irregular
```

`--mode both` selects **uniform** and **irregular_fixed_lambda**. Do not substitute `--mode irregular`: that compatibility mode changes the action-sampling temperature to the holding time and is not the comparison reported in the paper. `--no-plot` avoids the runner's historical population-SD plot; the second command creates the corrected sample-SD plot.

For a short execution check:

```bash
python comparison_uniform_irregular/lq_qfs_dcs_cqsm.py --smoke --no-plot --quiet --output-dir outputs/comparison_smoke
python comparison_uniform_irregular/report_results.py --input-dir outputs/comparison_smoke --no-plot
python -m unittest discover -s comparison_uniform_irregular -p "test_*.py"
```

The smoke option changes the horizon to 1, the seed count to 1, the checkpoint count to 30 and the base interval to at most 0.02. It is not a paper experiment. Its sample SD is unavailable and is written as JSON `null`.

## Protocol

The scalar state dynamics are

```text
dX = -X dt + a dW
r(x,a) = -(x^2 + x*a + a^2 + x + 2*a)
```

Each decision uses **one Euler--Maruyama state update**. States and sampled Gaussian actions are unbounded by default. Actions are resampled from the stationary Gaussian defined by the learned linear score. Critics and score parameters are updated during training.

| Setting | Value |
| --- | --- |
| Physical training horizon | 10000 |
| Base interval / uniform holding time | 0.1 |
| Independent training seeds per algorithm and law | 5 |
| Discount rate / action temperature | 1 / 0.1 |
| QFS/BQFS flow step | 0.05 |
| Critic and actor base learning rates | 0.01 |
| Prior scale `sigma_A` | 5 |
| Absolute BQFS uncertainty floor | 0.2 |
| BQFS uncertainty EMA decay / initial value | 0.98 / 0.2 |
| Critic and actor componentwise gradient bounds | 20 |
| Score-target bound | 100 |

The uncertainty proxy is half the absolute disagreement of the current twin critics. The smoothed scale is lower-bounded by 0.2 and mapped to `z = 2*sigma_Q^2/sigma_A^2`; there is no upper clipping of `z`. The learning-rate decay, parameter bounds and update ordering are in the unchanged runner.

For irregular sampling, first draw a bin with the probability below, then draw the holding time continuously and uniformly inside that bin. Values are relative to the base interval `Delta = 0.1`.

| Holding-time bin `u/Delta` | Probability |
| --- | --- |
| [0.001, 0.01] | 0.1 |
| [0.01, 0.05] | 0.1 |
| [0.05, 0.2] | 0.1 |
| [0.2, 0.5] | 0.1 |
| [0.5, 1.0] | 0.2 |
| [1.0, 1.5] | 0.4 |

The irregular law has mean holding time **0.070105**, whereas uniform sampling uses **0.1**. This original comparison is **not mean-matched**. The separate controlled holding-time sensitivity study uses five equal-mean laws and a different state/evaluation protocol.

With base seed zero, uniform run seeds are `11 + 1000*i` for QFS, `23 + 1000*i` for BQFS, and `37 + 1000*i` for CQSM, for `i = 0,...,4`. Irregular runs add 100000 to those seeds. Thus the original comparison uses different random streams across algorithms; it should not be described as the paired-stream design of the controlled study.

## Reward and uncertainty reporting

The metric is the physical-time cumulative training average

```text
sum_k u_k*r(x_k,a_k) / sum_k u_k
```

It includes learning and uses left-point running rewards. It is **not an independent evaluation of a frozen final policy**, so its numerical reward values are not interchangeable with those in the controlled study.

The unchanged runner saves:

- `lq_qfs_dcs_cqsm.npz`: seed curves on 300 physical-time checkpoints.
- `lq_qfs_dcs_cqsm_summary.json`: numerical settings and historical summary fields.

The historical runner's `std_final_average_reward` uses `ddof=0`, and its console prints **population variance**. Neither is the sample SD used in the corrected paper table. Use `report_results.py` for manuscript reporting. It recomputes means and sample SD with denominator `n_seeds - 1`, cross-checks the recorded means, and writes into `INPUT_DIR/paper_report` by default:

- `final_results_sample_sd.json` and `.csv`;
- `lq_qfs_dcs_cqsm_sample_sd.pdf` and `.png`, unless `--no-plot` is supplied.

For one seed, sample SD is JSON `null` and the plot has no shaded band. Raw NPZ/JSON outputs are never overwritten. Source hashes are recorded in the new report.

## Source provenance

This runner was copied from the original project file `Experiments/lq_qfs_dcs_cqsm.py`, SHA-256:

```text
6296d01ebb860123c5951b60a3036e5feddebf10cffbac7712e897cb002092ee
```

An archived historical reference has SHA-256 `c0bc6a1fa7cec4d9765c48b830c681d6ec6246ea378f6810c4b52f6a62b03522`. After normalizing its old algorithm label `DCS` to `BQFS`, all function/class syntax trees agree with the copied runner except `plot_results`; the remaining changes concern plot labels/titles. Training mathematics, defaults, initialization and seed formulas are unchanged.

The archived raw curves used for the corrected paper statistics have SHA-256 `8d622162f89eec777504e823a8f07b50a83a08566df7949d55279e5ed81be2f5`. These hashes document provenance; the reporting helper does not depend on the original project's archive or manuscript folders.
