"""Summarize saved LQ temporal-robustness runs without running experiments.

Usage: python summarize.py --output-dir results/lq_temporal_robustness

The unit of replication is a training seed. Evaluation episodes and saved
checkpoints are first averaged within each seed; neither is counted as an
independent training run. Incomplete/failed runs are retained in status tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCHEME_LABELS = {
    "uniform": "Uniform",
    "mild_irregular": "Mild irregular",
    "highly_irregular": "Highly irregular",
    "short_time_dominant": "Short-time dominant",
    "short_dominant": "Short-time dominant",
    "rare_long": "Rare long intervals",
    "rare_long_intervals": "Rare long intervals",
}
COLORS = {"BQFS": "#C44E52", "QFS": "#4C72B0"}
METRICS = (
    "final_matched_reward",
    "final_uniform_reward",
    "late_matched_reward",
    "late_uniform_reward",
    "final_q_mse",
    "final_gradient_mse",
    "late_q_mse",
    "late_gradient_mse",
    "final_training_average_reward",
    "final_legacy_training_average_reward",
)


def _native(value: Any) -> Any:
    """Convert NumPy values and nonfinite scalars to strict JSON values."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_native(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str] = ()) -> None:
    columns = list(fields)
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _native(v) for k, v in row.items()})


def _stats(values: Iterable[float]) -> dict[str, Any]:
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    return {
        "n": int(a.size),
        "mean": float(a.mean()) if a.size else None,
        "std": float(a.std(ddof=1)) if a.size > 1 else None,
        "min": float(a.min()) if a.size else None,
        "max": float(a.max()) if a.size else None,
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _read_trace(path: Path) -> dict[str, np.ndarray]:
    trace = _load_npz(path)
    required = ("checkpoint_times", "actual_times", "average_reward", "q_mse", "gradient_mse", "valid")
    for key in required:
        if key not in trace:
            raise ValueError(f"trace.npz is missing {key}")
    n = len(trace["checkpoint_times"])
    if n == 0 or any(trace[key].shape != (n,) for key in required):
        raise ValueError("trace checkpoint fields must be nonempty vectors of equal length")
    times = trace["checkpoint_times"]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("requested checkpoint times must be finite and strictly increasing")
    valid = trace["valid"].astype(bool)
    valid &= np.isfinite(trace["actual_times"])
    # The cumulative reward is undefined at t=0; Q/gradient diagnostics are not.
    valid &= np.isfinite(trace["average_reward"]) | (times == 0.0)
    valid &= np.isfinite(trace["q_mse"]) & (trace["q_mse"] >= 0)
    valid &= np.isfinite(trace["gradient_mse"]) & (trace["gradient_mse"] >= 0)
    trace["valid"] = valid
    if not valid[-1]:
        raise ValueError("final trace checkpoint is invalid/nonfinite")
    if trace["actual_times"][-1] < times[-1] - 1e-8 * max(1.0, abs(float(times[-1]))):
        raise ValueError("run did not reach the final requested checkpoint")
    return trace


def _read_evaluation(path: Path, trace: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    evaluation = _load_npz(path)
    for key in ("checkpoint_indices", "schemes", "rewards"):
        if key not in evaluation:
            raise ValueError(f"evaluation.npz is missing {key}")
    indices = evaluation["checkpoint_indices"]
    rewards = evaluation["rewards"]
    schemes = evaluation["schemes"].astype(str)
    if indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("evaluation checkpoint indices must be a nonempty integer vector")
    if np.any(np.diff(indices) <= 0) or indices[0] < 0 or indices[-1] != len(trace["valid"]) - 1:
        raise ValueError("evaluation indices must increase and include the final trace checkpoint")
    if rewards.ndim != 3 or rewards.shape[:2] != (len(indices), len(schemes)) or rewards.shape[2] < 1:
        raise ValueError("evaluation rewards must have shape (checkpoints, schemes, episodes)")
    if len(np.unique(schemes)) != len(schemes) or not {"matched", "uniform"}.issubset(schemes):
        raise ValueError("evaluation schemes must be unique and include matched and uniform")
    if not np.isfinite(rewards).all() or not trace["valid"][indices].all():
        raise ValueError("held-out evaluation contains invalid checkpoints or nonfinite rewards")
    for key in ("episode_times", "episode_steps"):
        if key in evaluation:
            a = evaluation[key]
            if a.shape != rewards.shape or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError(f"{key} must match reward shape and be finite/positive")
    evaluation["schemes"] = schemes
    return evaluation


def _extract_metrics(record: dict[str, Any], trace: dict[str, np.ndarray],
                     evaluation: dict[str, np.ndarray] | None, tail_fraction: float) -> None:
    valid = trace["valid"]
    times = trace["checkpoint_times"]
    tail = valid & (times >= (1.0 - tail_fraction) * times[-1] - 1e-10)
    for source, label in (("q_mse", "q_mse"), ("gradient_mse", "gradient_mse")):
        record[f"final_{label}"] = float(trace[source][-1])
        record[f"late_{label}"] = float(trace[source][tail].mean())
    record["final_training_average_reward"] = float(trace["average_reward"][-1])
    record["final_legacy_training_average_reward"] = (
        float(trace["legacy_average_reward"][-1]) if "legacy_average_reward" in trace else None
    )
    record["final_checkpoint_actual_time"] = float(trace["actual_times"][-1])
    record["late_trace_checkpoints"] = int(tail.sum())
    if evaluation is not None:
        eval_tail = times[evaluation["checkpoint_indices"]] >= (1.0 - tail_fraction) * times[-1] - 1e-10
        record["evaluation_episodes_per_checkpoint"] = int(evaluation["rewards"].shape[2])
        record["late_evaluation_checkpoints"] = int(eval_tail.sum())
        for name in ("matched", "uniform"):
            positions = np.flatnonzero(evaluation["schemes"] == name)
            if len(positions):
                values = evaluation["rewards"][:, int(positions[0]), :]
                record[f"final_{name}_reward"] = float(values[-1].mean())
                record[f"late_{name}_reward"] = float(values[eval_tail].mean()) if eval_tail.any() else None


def _record(directory: Path, scheme: str, algorithm: str, seed: int,
            expected_hash: str | None, tail_fraction: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "scheme": scheme, "algorithm": algorithm, "seed": seed,
        "reported_status": "missing", "summary_status": "missing",
        "eligible": False, "reason": "run.json is absent", "run_directory": str(directory),
    }
    result.update({metric: None for metric in METRICS})
    metadata_path = directory / "run.json"
    if not metadata_path.exists():
        return result
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("scheme"), metadata.get("algorithm"), int(metadata.get("seed", -1))) != (scheme, algorithm, seed):
            raise ValueError("run identity disagrees with directory/manifest identity")
        result["reported_status"] = str(metadata.get("status", "unknown"))
        for key in ("config_hash", "steps", "physical_time", "wall_seconds", "failure_stage", "failure"):
            result[key] = metadata.get(key)
        for group in ("sampling", "diagnostics"):
            for key, value in metadata.get(group, {}).items():
                result[f"{group}_{key}"] = value
        for numerator, denominator in (
            ("floor_active_steps", "critic_updates"),
            ("critic_grad_clipped_updates", "critic_updates"),
            ("critic_parameter_clipped_updates", "critic_updates"),
            ("actor_target_clipped_updates", "actor_updates"),
            ("actor_grad_clipped_updates", "actor_updates"),
            ("actor_parameter_clipped_updates", "actor_updates"),
        ):
            if numerator == "floor_active_steps" and algorithm != "BQFS":
                continue
            count = metadata.get("diagnostics", {}).get(numerator)
            total = metadata.get("diagnostics", {}).get(denominator)
            if count is not None and total:
                result[f"diagnostics_{numerator}_fraction"] = float(count) / float(total)
        # Retain available final training metrics even if evaluation is absent.
        trace = _read_trace(directory / "trace.npz")
        _extract_metrics(result, trace, None, tail_fraction)
        result["_trace"] = trace
        if result["reported_status"] != "completed":
            result["summary_status"] = "failed" if result["reported_status"] == "failed" else "incomplete"
            result["reason"] = str(metadata.get("failure") or "run status is not completed")
            return result
        if expected_hash is not None and metadata.get("config_hash") != expected_hash:
            raise ValueError("run configuration hash does not match manifest")
        evaluation = _read_evaluation(directory / "evaluation.npz", trace)
        _extract_metrics(result, trace, evaluation, tail_fraction)
        result["_evaluation"] = evaluation
        result.update(eligible=True, summary_status="eligible", reason="")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, EOFError, zipfile.BadZipFile) as error:
        if result["reported_status"] == "failed":
            result["summary_status"] = "failed"
        else:
            result["summary_status"] = "incomplete"
        result["reason"] = f"{result.get('failure') or ''}; {type(error).__name__}: {error}".lstrip("; ")
    return result


def _public(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def _group_summary(records: list[dict[str, Any]], schemes: list[str], algorithms: list[str]) -> list[dict[str, Any]]:
    rows = []
    for scheme in schemes:
        for algorithm in algorithms:
            group = [r for r in records if r["scheme"] == scheme and r["algorithm"] == algorithm]
            eligible = [r for r in group if r["eligible"]]
            row: dict[str, Any] = {
                "scheme": scheme, "algorithm": algorithm, "expected_seeds": len(group),
                "eligible_seeds": len(eligible),
                "failed_seeds": sum(r["summary_status"] == "failed" for r in group),
                "missing_seeds": sum(r["summary_status"] == "missing" for r in group),
                "incomplete_seeds": sum(r["summary_status"] == "incomplete" for r in group),
            }
            for metric in METRICS:
                for statistic, value in _stats(r[metric] for r in eligible if r[metric] is not None).items():
                    row[f"{metric}_{statistic}"] = value
            rows.append(row)
    return rows


def _paired(records: list[dict[str, Any]], schemes: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs, summaries = [], []
    for scheme in schemes:
        by_algorithm = {
            name: {r["seed"]: r for r in records if r["scheme"] == scheme and r["algorithm"] == name and r["eligible"]}
            for name in ("BQFS", "QFS")
        }
        seeds = sorted(set(by_algorithm["BQFS"]) & set(by_algorithm["QFS"]))
        for metric in METRICS:
            differences = []
            for seed in seeds:
                b, q = by_algorithm["BQFS"][seed][metric], by_algorithm["QFS"][seed][metric]
                if b is None or q is None:
                    continue
                difference = float(b - q)
                pairs.append({"scheme": scheme, "seed": seed, "metric": metric,
                              "BQFS": b, "QFS": q, "BQFS_minus_QFS": difference})
                differences.append(difference)
            summaries.append({"scheme": scheme, "metric": metric, **_stats(differences)})
    return pairs, summaries


def _save_figure(fig: plt.Figure, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_final(records: list[dict[str, Any]], schemes: list[str], algorithms: list[str], directory: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    metric_labels = (("final_matched_reward", "Final frozen-policy average reward"),
                     ("final_q_mse", "Final Q* reference MSE"),
                     ("final_gradient_mse", "Final action-gradient reference MSE"))
    x = np.arange(len(schemes))
    offsets = np.linspace(-0.18, 0.18, len(algorithms)) if len(algorithms) > 1 else np.zeros(1)
    for ax, (metric, title) in zip(axes, metric_labels):
        for j, algorithm in enumerate(algorithms):
            color = COLORS.get(algorithm, plt.get_cmap("tab10")(j))
            for i, scheme in enumerate(schemes):
                values = [r[metric] for r in records if r["scheme"] == scheme and r["algorithm"] == algorithm
                          and r["eligible"] and r[metric] is not None]
                if not values:
                    continue
                values = np.asarray(values, dtype=float)
                center = x[i] + offsets[j]
                jitter = np.linspace(-0.045, 0.045, len(values)) if len(values) > 1 else np.zeros(1)
                ax.scatter(center + jitter, values, s=18, alpha=0.55, color=color, zorder=3)
                ax.plot(center, values.mean(), marker="D", color=color, markersize=5, zorder=5)
                if len(values) > 1:
                    sd = float(values.std(ddof=1))
                    lower = min(sd, float(values.mean())) if metric.endswith("mse") else sd
                    ax.errorbar(center, values.mean(), yerr=np.array([[lower], [sd]]),
                                color=color, capsize=4, linewidth=1.4, zorder=4)
        ax.set(title=title, xticks=x, xticklabels=[SCHEME_LABELS.get(s, s) for s in schemes])
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.22)
        if metric.endswith("mse"):
            ax.set_yscale("symlog", linthresh=1e-6)
            ax.set_ylabel("MSE (symlog scale; zero retained)")
        else:
            ax.set_ylabel("Conditional-integral reward / physical time")
    handles = [Line2D([], [], color=COLORS.get(a, plt.get_cmap("tab10")(j)), marker="D", label=a)
               for j, a in enumerate(algorithms)]
    fig.legend(handles=handles, loc="upper center", ncol=max(1, len(algorithms)), frameon=False)
    counts = []
    for scheme in schemes:
        counts.append(SCHEME_LABELS.get(scheme, scheme) + ": " + ", ".join(
            f"{algorithm} {sum(r['eligible'] for r in records if r['scheme'] == scheme and r['algorithm'] == algorithm)}"
            f"/{sum(1 for r in records if r['scheme'] == scheme and r['algorithm'] == algorithm)}"
            for algorithm in algorithms))
    fig.text(0.01, 0.005, "Eligible/planned seeds: " + " | ".join(counts) +
             "\nDots: seeds; diamonds: means; whiskers: sample SD. Failed/missing/incomplete runs are excluded. "
             "MSE lower whiskers stop at zero.", fontsize=8)
    fig.tight_layout(rect=(0, 0.16, 1, 0.92))
    _save_figure(fig, directory, "final_metrics")


def _plot_curves(records: list[dict[str, Any]], schemes: list[str], algorithms: list[str], directory: Path) -> list[dict[str, Any]]:
    fig, axes = plt.subplots(len(schemes), 3, figsize=(14, 3.2 * len(schemes)), squeeze=False)
    metrics = (("average_reward", "Cumulative training average reward"),
               ("q_mse", "Q* reference MSE"), ("gradient_mse", "Action-gradient reference MSE"))
    curve_rows = []
    for row_index, scheme in enumerate(schemes):
        for algorithm_index, algorithm in enumerate(algorithms):
            group = [r for r in records if r["scheme"] == scheme and r["algorithm"] == algorithm and r["eligible"]]
            if not group:
                continue
            times = group[0]["_trace"]["checkpoint_times"]
            if any(r["_trace"]["checkpoint_times"].shape != times.shape or
                   not np.allclose(r["_trace"]["checkpoint_times"], times, rtol=0, atol=1e-10) for r in group):
                raise ValueError(f"incompatible checkpoint grids in {scheme}/{algorithm}; refusing to mix runs")
            color = COLORS.get(algorithm, plt.get_cmap("tab10")(algorithm_index))
            actual = np.stack([r["_trace"]["actual_times"] for r in group])
            for column_index, (metric, title) in enumerate(metrics):
                ax = axes[row_index, column_index]
                values = np.stack([np.where(r["_trace"]["valid"], r["_trace"][metric], np.nan) for r in group])
                means = np.full(len(times), np.nan)
                sds = np.full(len(times), np.nan)
                for index, requested_time in enumerate(times):
                    stats = _stats(values[:, index])
                    if stats["n"]:
                        means[index] = stats["mean"]
                    if stats["std"] is not None:
                        sds[index] = stats["std"]
                    actual_stats = _stats(actual[np.isfinite(values[:, index]), index])
                    curve_rows.append({"scheme": scheme, "algorithm": algorithm, "metric": metric,
                                       "requested_time": float(requested_time), **stats,
                                       "actual_time_mean": actual_stats["mean"],
                                       "actual_time_min": actual_stats["min"], "actual_time_max": actual_stats["max"]})
                ax.plot(times, means, color=color, label=f"{algorithm} (n={len(group)})", linewidth=1.5)
                low = means - sds
                if metric != "average_reward":
                    low = np.maximum(0.0, low)
                ax.fill_between(times, low, means + sds, color=color, alpha=0.15)
                if row_index == 0:
                    ax.set_title(title)
                if metric != "average_reward":
                    ax.set_yscale("symlog", linthresh=1e-6)
        for column_index, ax in enumerate(axes[row_index]):
            ax.grid(alpha=0.20)
            ax.set_xlabel("Requested physical checkpoint time")
            ax.set_ylabel(SCHEME_LABELS.get(scheme, scheme) + ("\nMSE (symlog; zero retained)" if column_index else "\nAverage reward"))
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, fontsize=8, frameon=False)
            else:
                ax.text(0.5, 0.5, "No eligible completed runs", transform=ax.transAxes, ha="center", fontsize=9)
    fig.suptitle("Training diagnostics: means and sample SD across eligible training seeds", fontsize=13)
    fig.text(0.01, 0.005, "Curves are indexed by requested checkpoints; actual crossing times are saved in curve_summary.csv. "
             "Reward here is the cumulative training diagnostic, not frozen-policy evaluation. "
             "MSE bands stop at zero.", fontsize=8)
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    _save_figure(fig, directory, "training_curves")
    return curve_rows


def summarize_output(output_dir: Path) -> None:
    """Write CSV/JSON and figures from persisted runs; never starts training."""
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    config = manifest.get("config", {})
    tail_fraction = float(config.get("eval_tail_fraction", 0.2))
    if not 0 < tail_fraction <= 1:
        raise ValueError("eval_tail_fraction must be in (0, 1]")
    identities = []
    for path in sorted((output_dir / "runs").glob("*/*/seed_*/run.json")):
        try:
            identities.append((path.parent.parent.parent.name, path.parent.parent.name,
                               int(path.parent.name.removeprefix("seed_"))))
        except ValueError:
            continue
    schemes = list(manifest.get("schemes") or dict.fromkeys(x[0] for x in identities))
    algorithms = list(manifest.get("algorithms") or manifest.get("algs") or dict.fromkeys(x[1] for x in identities))
    seeds = [int(seed) for seed in (manifest.get("seeds") or sorted({x[2] for x in identities}))]
    if not schemes or not algorithms or not seeds:
        raise ValueError("no planned runs in manifest and no run.json files found")
    expected_hash = manifest.get("config_hash")
    records = [_record(output_dir / "runs" / scheme / algorithm / f"seed_{seed}", scheme, algorithm, seed,
                       expected_hash, tail_fraction)
               for scheme in schemes for algorithm in algorithms for seed in seeds]
    planned = {(r["scheme"], r["algorithm"], r["seed"]) for r in records}
    unplanned = sorted(set(identities) - planned)
    directory = output_dir / "reports"
    directory.mkdir(exist_ok=True)
    public = [_public(record) for record in records]
    summary_rows = _group_summary(records, schemes, algorithms)
    pair_rows, pair_summary = _paired(records, schemes)
    _write_csv(directory / "run_status.csv", public, ("scheme", "algorithm", "seed", "reported_status", "summary_status", "eligible", "reason"))
    _write_csv(directory / "per_seed_metrics.csv", public, ("scheme", "algorithm", "seed", "eligible", *METRICS))
    _write_csv(directory / "summary.csv", summary_rows)
    _write_csv(directory / "paired_differences.csv", pair_rows, ("scheme", "seed", "metric", "BQFS", "QFS", "BQFS_minus_QFS"))
    _write_csv(directory / "paired_summary.csv", pair_summary)
    report = {
        "schema_version": 1, "source_output_directory": str(output_dir), "config_hash": expected_hash,
        "schemes": schemes, "algorithms": algorithms, "seeds": seeds,
        "planned_runs": len(records), "eligible_runs": sum(r["eligible"] for r in records),
        "failed_runs": sum(r["summary_status"] == "failed" for r in records),
        "missing_runs": sum(r["summary_status"] == "missing" for r in records),
        "incomplete_runs": sum(r["summary_status"] == "incomplete" for r in records),
        "unplanned_discovered_runs_excluded": [dict(zip(("scheme", "algorithm", "seed"), key)) for key in unplanned],
        "definitions": {
            "replication_unit": "independent training seed; episodes/checkpoints are averaged within seed",
            "std": "sample standard deviation across eligible training seeds (ddof=1); null for n<2",
            "eligibility": "completed status, matching configuration hash when supplied, valid final trace, finite held-out evaluation including final checkpoint",
            "final_matched_reward": "mean held-out episode time-average conditional-integral reward at the final frozen checkpoint, using matched holding-time law",
            "final_uniform_reward": "same final frozen policy evaluated with uniform holding times",
            "late_window": f"requested checkpoint times in the final {100 * tail_fraction:g}% of training physical time; first averaged within each seed",
            "training_average_reward": "cumulative conditional expected reward integrals / elapsed physical time during learning; distinct from frozen-policy evaluation",
            "reference_errors": "fixed-grid MSE against continuous-time optimal Q* and its action derivative; includes policy mismatch and is not pure current-policy estimation error",
            "paired_difference": "BQFS minus QFS for the same scheme and training seed; only jointly eligible seeds are used",
            "failure_handling": "failures/missing/incomplete runs are listed explicitly and excluded from conditional-on-success performance statistics",
        },
        "groups": summary_rows, "paired_groups": pair_summary, "runs": public,
    }
    # Save tables/status before plotting so a rendering error cannot hide failures.
    _write_json(directory / "summary.json", report)
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        _plot_final(records, schemes, algorithms, directory)
        curve_rows = _plot_curves(records, schemes, algorithms, directory)
    _write_csv(directory / "curve_summary.csv", curve_rows,
               ("scheme", "algorithm", "metric", "requested_time", "n", "mean", "std", "actual_time_mean", "actual_time_min", "actual_time_max"))
    print(f"Reports saved to {directory} ({report['eligible_runs']}/{report['planned_runs']} eligible runs)")
    if report["failed_runs"] or report["missing_runs"] or report["incomplete_runs"]:
        print(f"Excluded: failed={report['failed_runs']}, missing={report['missing_runs']}, incomplete={report['incomplete_runs']}; see run_status.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="directory containing manifest.json and runs/")
    args = parser.parse_args()
    summarize_output(args.output_dir)


if __name__ == "__main__":
    main()
