"""Report the original LQ comparison using sample standard deviations.

This module reads completed runs. It never trains, evaluates a policy, or
modifies the runner's raw NPZ/JSON outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ALGORITHMS = ("CQSM", "QFS", "BQFS")
MODES = ("uniform", "irregular_fixed_lambda", "irregular")
STEM = "lq_qfs_dcs_cqsm"


def final_statistics(curves: np.ndarray) -> dict:
    """Summarize the final checkpoint; one seed cannot estimate sample SD."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 2 or not all(curves.shape) or not np.isfinite(curves).all():
        raise ValueError("Expected a nonempty, finite array with shape (seeds, checkpoints)")
    final = curves[:, -1]
    return {
        "n_seeds": int(final.size),
        "mean": float(final.mean()),
        "sample_sd": float(final.std(ddof=1)) if final.size > 1 else None,
        "population_variance": float(final.var(ddof=0)),
    }


def load_results(input_dir: Path) -> tuple[np.ndarray, dict, dict, dict]:
    """Load the runner's outputs and cross-check dimensions and recorded means."""
    raw_path = input_dir / f"{STEM}.npz"
    summary_path = input_dir / f"{STEM}_summary.json"
    metadata = json.loads(summary_path.read_text(encoding="utf-8"))
    curves, statistics = {}, {}
    with np.load(raw_path, allow_pickle=False) as raw:
        times = np.asarray(raw["eval_times"], dtype=float).copy()
        if (times.ndim != 1 or times.size < 2 or not np.isfinite(times).all()
                or not np.all(np.diff(times) > 0)):
            raise ValueError("eval_times must be a finite, strictly increasing one-dimensional grid")
        for mode in MODES:
            if mode not in metadata["summaries"]:
                continue
            curves[mode], statistics[mode] = {}, {}
            for algorithm in ALGORITHMS:
                values = np.asarray(raw[f"{mode}_{algorithm}"], dtype=float).copy()
                stats = final_statistics(values)
                if values.shape[1] != times.size:
                    raise ValueError(f"Checkpoint count mismatch for {mode}/{algorithm}")
                expected_seeds = metadata["config"].get("n_seeds")
                if expected_seeds is not None and values.shape[0] != expected_seeds:
                    raise ValueError(f"Seed count mismatch for {mode}/{algorithm}")
                recorded = metadata["summaries"][mode][algorithm]["mean_final_average_reward"]
                if not np.isclose(stats["mean"], recorded, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"NPZ and JSON mean mismatch for {mode}/{algorithm}")
                curves[mode][algorithm], statistics[mode][algorithm] = values, stats
    if not curves:
        raise ValueError("No supported sampling modes were found in the summary")
    return times, curves, statistics, metadata


def plot_results(times: np.ndarray, curves: dict, output_dir: Path) -> None:
    """Plot seed means and sample-SD bands; omit bands for a single seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"CQSM": "#ff7f0e", "QFS": "#1f77b4", "BQFS": "#d62728"}
    styles = {"CQSM": ":", "QFS": "-", "BQFS": "--"}
    titles = {"uniform": "Uniform holding time",
              "irregular_fixed_lambda": "Irregular holding time (fixed action temperature)",
              "irregular": "Compatibility mode (action temperature = holding time)"}
    with plt.rc_context({"font.family": "serif", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(curves), figsize=(6.5 * len(curves), 4.4), sharey=True)
        for ax, (mode, by_algorithm) in zip(np.atleast_1d(axes), curves.items()):
            for algorithm in ALGORITHMS:
                values = by_algorithm[algorithm]
                mean = values.mean(axis=0)
                ax.plot(times, mean, label=algorithm, color=colors[algorithm],
                        ls=styles[algorithm], lw=2)
                if values.shape[0] > 1:
                    sd = values.std(axis=0, ddof=1)
                    ax.fill_between(times, mean - sd, mean + sd,
                                    color=colors[algorithm], alpha=0.15, linewidth=0)
            ax.set_title(titles[mode])
            ax.set_xlabel("Physical time")
            ax.set_ylabel("Cumulative average reward")
            ax.axhline(0, color="0.5", ls=":", lw=0.8)
            ax.grid(alpha=0.18)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        for extension in ("pdf", "png"):
            fig.savefig(output_dir / f"{STEM}_sample_sd.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        help="default: INPUT_DIR/paper_report; raw outputs are never overwritten")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or args.input_dir / "paper_report"
    times, curves, statistics, metadata = load_results(args.input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "metric": "physical-time cumulative training average of left-point running rewards",
        "uncertainty": "sample standard deviation across training seeds, ddof=1",
        "single_seed_sample_sd": "unavailable (JSON null); no shaded band is drawn",
        "config": metadata["config"],
        "lq_params": metadata.get("lq_params", {}),
        "source_sha256": {
            name: hashlib.sha256((args.input_dir / name).read_bytes()).hexdigest()
            for name in (f"{STEM}.npz", f"{STEM}_summary.json")
        },
        "groups": statistics,
    }
    (output_dir / "final_results_sample_sd.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output_dir / "final_results_sample_sd.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sampling_mode", "algorithm", "n_seeds", "mean", "sample_sd", "population_variance"])
        for mode, by_algorithm in statistics.items():
            for algorithm, stats in by_algorithm.items():
                writer.writerow([mode, algorithm, stats["n_seeds"], stats["mean"],
                                 stats["sample_sd"], stats["population_variance"]])
    if not args.no_plot:
        plot_results(times, curves, output_dir)
    print(f"Wrote sample-SD report to {output_dir}")


if __name__ == "__main__":
    main()
