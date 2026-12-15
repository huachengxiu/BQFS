"""Portable CPU-only LQ temporal-discretization robustness experiment.

Run --describe-only to inspect the protocol without training. See README.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time
import zipfile

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from math_utils import (
    analytic_reference, conditional_reward_integral,
    critic_metrics, exact_state_transition,
)

SCHEMES = (
    "uniform", "mild_irregular", "highly_irregular",
    "short_time_dominant", "rare_long",
)
ALGORITHMS = ("BQFS", "QFS")
SCHEME_IDS = {name: i for i, name in enumerate(SCHEMES)}


@dataclass(frozen=True)
class Config:
    dt: float = 0.1
    total_time: float = 10000.0
    checkpoints: int = 101
    lambda_base: float = 0.1
    beta: float = 1.0
    tau: float = 0.05
    critic_lr: float = 0.01
    actor_lr: float = 0.01
    sigma_A: float = 5.0
    sigma_q_floor: float = 0.2
    ema_decay: float = 0.98
    critic_grad_clip: float = 20.0
    actor_grad_clip: float = 20.0
    score_target_clip: float = 100.0
    critic_parameter_bound: float = 10000.0
    score_log_precision_bound: float = 10.0
    score_linear_bound: float = 50.0
    eval_episodes: int = 20
    eval_horizon: float = 20.0
    eval_burn_in: float = 5.0
    eval_snapshots: int = 5
    eval_tail_fraction: float = 0.2

    def validate(self) -> None:
        positive = (
            "dt", "total_time", "lambda_base", "beta", "tau", "critic_lr",
            "actor_lr", "sigma_A", "sigma_q_floor", "critic_grad_clip",
            "actor_grad_clip", "score_target_clip", "critic_parameter_bound",
            "score_log_precision_bound", "score_linear_bound", "eval_horizon",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.beta != 1.0:
            raise ValueError("This reference implementation fixes beta=1")
        if self.checkpoints < 2 or self.eval_snapshots < 1 or self.eval_episodes < 1:
            raise ValueError("Need >=2 checkpoints and positive evaluation counts")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must be in [0,1)")
        if not 0 < self.eval_tail_fraction <= 1:
            raise ValueError("eval_tail_fraction must be in (0,1]")
        if not math.isfinite(self.eval_burn_in) or self.eval_burn_in < 0:
            raise ValueError("eval_burn_in must be finite and nonnegative")


def distribution(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Integer ticks; one tick is dt/5. All laws have E[ticks]=5."""
    if name == "uniform":
        ticks, probabilities = [5], [1.0]
    elif name == "mild_irregular":
        ticks, probabilities = [4, 5, 6], [1 / 3] * 3
    elif name == "highly_irregular":
        ticks, probabilities = list(range(1, 10)), [1 / 9] * 9
    elif name == "short_time_dominant":
        ticks, probabilities = [1, 21], [0.8, 0.2]
    elif name == "rare_long":
        ticks, probabilities = [4] + list(range(15, 34)), [0.95] + [0.05 / 19] * 19
    else:
        raise ValueError(f"Unknown scheme: {name}")
    return np.asarray(ticks, dtype=np.int64), np.asarray(probabilities, dtype=float)


def describe_distributions(dt: float) -> dict:
    answer = {}
    for name in SCHEMES:
        ticks, p = distribution(name)
        values = ticks * (dt / 5.0)
        mean = float(p @ values)
        variance = float(p @ (values - mean) ** 2)
        answer[name] = {
            "holding_times": values.tolist(), "probabilities": p.tolist(),
            "mean": mean, "std": math.sqrt(variance),
            "cv": math.sqrt(variance) / mean,
            "min": float(values.min()), "max": float(values.max()),
            "probability_at_or_below_0.2_dt": float(p[ticks <= 1].sum()),
        }
    return answer


class Sampler:
    def __init__(self, name: str, rng: np.random.Generator):
        self.ticks, probabilities = distribution(name)
        self.cdf = np.cumsum(probabilities)
        self.cdf[-1] = 1.0
        self.rng = rng

    def draw(self) -> int:
        return int(self.ticks[np.searchsorted(self.cdf, self.rng.random(), side="right")])


def rng_for(seed: int, scheme: str, stream: int, *extra: int) -> np.random.Generator:
    # No algorithm ID: paired algorithms share initialization, grids and innovations.
    return np.random.default_rng(np.random.SeedSequence([seed, SCHEME_IDS[scheme], stream, *extra]))


def require_finite(*values) -> None:
    if not all(np.all(np.isfinite(v)) for v in values):
        raise FloatingPointError("Non-finite state, target, gradient or parameter")


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def features(x: float, action: float) -> np.ndarray:
    return np.asarray([0.5 * x * x, x, 0.5 * action * action, action, x * action, 1.0])


def action_at(v: np.ndarray, x: float, innovation: float) -> float:
    precision = math.exp(float(v[0]))
    action = (v[1] * x + v[2]) / precision + innovation / math.sqrt(precision)
    require_finite(action)
    return float(action)


def running_reward(x: float, action: float) -> float:
    return -(x * x + x * action + action * action + x + 2.0 * action)


def learning_rate(step: int, base: float) -> float:
    return base / max(1.0, math.sqrt(math.log(max(2, step + 1))))


class SamplingStats:
    def __init__(self):
        self.count = self.executed_count = self.terminal_adjustments = 0
        self.total = self.total_sq = self.executed_total = 0.0
        self.low = self.executed_low = math.inf
        self.high = self.executed_high = -math.inf
        self.short_count = 0

    def add(self, proposal: float, executed: float, dt: float):
        self.count += 1
        self.total += proposal
        self.total_sq += proposal * proposal
        self.low, self.high = min(self.low, proposal), max(self.high, proposal)
        self.short_count += int(proposal <= 0.2 * dt + 1e-12)
        self.executed_count += 1
        self.executed_total += executed
        self.executed_low = min(self.executed_low, executed)
        self.executed_high = max(self.executed_high, executed)
        self.terminal_adjustments += int(executed < proposal - 1e-10)

    def result(self) -> dict:
        if not self.count:
            return {"proposal_count": 0, "executed_count": 0}
        mean = self.total / self.count
        std = math.sqrt(max(0.0, self.total_sq / self.count - mean * mean))
        return {
            "proposal_count": self.count, "proposal_mean": mean, "proposal_std": std,
            "proposal_cv": std / mean, "proposal_min": self.low, "proposal_max": self.high,
            "proposal_short_fraction": self.short_count / self.count,
            "executed_count": self.executed_count,
            "executed_mean": self.executed_total / self.executed_count,
            "executed_min": self.executed_low, "executed_max": self.executed_high,
            "terminal_adjustments": self.terminal_adjustments,
        }


def initialize_trace(cfg: Config) -> dict:
    count = cfg.checkpoints
    return {
        "checkpoint_times": np.linspace(0.0, cfg.total_time, count),
        "actual_times": np.full(count, np.nan),
        "average_reward": np.full(count, np.nan),
        "legacy_average_reward": np.full(count, np.nan),
        "critic_theta": np.full((count, 2, 6), np.nan),
        "score_v": np.full((count, 3), np.nan),
        "q_mse": np.full(count, np.nan), "gradient_mse": np.full(count, np.nan),
        "q_mse_twins": np.full((count, 2), np.nan),
        "gradient_mse_twins": np.full((count, 2), np.nan),
        "valid": np.zeros(count, dtype=bool),
    }


def snapshot(trace: dict, index: int, elapsed: float, reward: float, legacy: float,
             theta: np.ndarray, v: np.ndarray, reference: np.ndarray) -> None:
    trace["actual_times"][index] = elapsed
    # t=0 reward is undefined; retain NaN, not an artificial reward of zero.
    if elapsed > 0:
        trace["average_reward"][index] = reward / elapsed
        trace["legacy_average_reward"][index] = legacy / elapsed
    trace["critic_theta"][index] = theta
    trace["score_v"][index] = v
    metrics = critic_metrics(theta, reference)
    for name in ("q_mse", "gradient_mse", "q_mse_twins", "gradient_mse_twins"):
        trace[name][index] = metrics[name]
    trace["valid"][index] = True


def train(cfg: Config, scheme: str, algorithm: str, seed: int,
          trace: dict, diagnostics: dict, stats: SamplingStats, progress: dict) -> None:
    # Initialization is also shared across distributions for each seed.
    init_rng = np.random.default_rng(np.random.SeedSequence([seed, 900]))
    theta = np.stack([np.zeros(6), init_rng.normal(0.0, 1e-3, size=6)])
    v = init_rng.uniform(0.0, 1.0, size=3)
    reference = analytic_reference(cfg.lambda_base)
    snapshot(trace, 0, 0.0, 0.0, 0.0, theta, v, reference)
    sampler = Sampler(scheme, rng_for(seed, scheme, 1))
    action_rng, state_rng = rng_for(seed, scheme, 2), rng_for(seed, scheme, 3)
    elapsed = x = cumulative_reward = legacy_reward = 0.0
    sigma_ema = cfg.sigma_q_floor
    ticks_elapsed = step = 0
    next_checkpoint = 1
    quantum = cfg.dt / 5.0
    guard = math.ceil(cfg.total_time / quantum) + 2
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        while elapsed < cfg.total_time:
            if step >= guard:
                raise RuntimeError("Sampler exceeded minimum-interval step guard")
            proposed_ticks = sampler.draw()
            proposal = proposed_ticks * quantum
            ticks_elapsed += proposed_ticks
            new_time = min(cfg.total_time, ticks_elapsed * quantum)
            duration = new_time - elapsed
            if duration <= 0:
                raise RuntimeError("Non-positive realized holding time")
            step += 1
            action = action_at(v, x, float(action_rng.normal()))
            next_x = exact_state_transition(x, action, duration, float(state_rng.normal()))
            next_action = action_at(v, next_x, float(action_rng.normal()))
            phi = features(x, action)
            next_phi = features(next_x, next_action)
            precision = math.exp(float(v[0]))
            psi = -precision * action + v[1] * x + v[2]
            reward = running_reward(x, action)
            ell = reward - 0.5 * cfg.lambda_base * psi * psi
            current_q = theta @ phi
            next_q = float(np.min(theta @ next_phi))
            increment = math.exp(-cfg.beta * duration) * next_q - current_q
            if algorithm == "QFS":
                residual = ell + increment / duration
            else:
                disagreement = 0.5 * abs(current_q[0] - current_q[1])
                sigma_ema = cfg.ema_decay * sigma_ema + (1 - cfg.ema_decay) * disagreement
                sigma = max(float(sigma_ema), cfg.sigma_q_floor)
                z = 2.0 * sigma * sigma / (cfg.sigma_A * cfg.sigma_A)
                require_finite(sigma_ema, z)
                residual = ell + (1.0 + duration / (duration * duration + z)) * increment
                diagnostics["floor_active_steps"] += int(sigma_ema <= cfg.sigma_q_floor)
            gradient = residual[:, None] * phi[None, :]
            require_finite(next_x, ell, gradient)
            diagnostics["critic_grad_clipped_updates"] += int(np.any(np.abs(gradient) > cfg.critic_grad_clip))
            candidate_theta = theta + cfg.tau * learning_rate(step, cfg.critic_lr) * np.clip(
                gradient, -cfg.critic_grad_clip, cfg.critic_grad_clip)
            diagnostics["critic_parameter_clipped_updates"] += int(np.any(np.abs(candidate_theta) > cfg.critic_parameter_bound))
            theta = np.clip(candidate_theta, -cfg.critic_parameter_bound, cfg.critic_parameter_bound)
            diagnostics["critic_updates"] += 1

            # Same actor update and stabilization in both algorithms.
            q_gradient = float(np.mean(theta[:, 2] * action + theta[:, 3] + theta[:, 4] * x))
            raw_target = q_gradient / cfg.lambda_base
            diagnostics["actor_target_clipped_updates"] += int(abs(raw_target) > cfg.score_target_clip)
            target = float(np.clip(raw_target, -cfg.score_target_clip, cfg.score_target_clip))
            actor_gradient = (target - psi) * np.asarray([-precision * action, x, 1.0])
            require_finite(actor_gradient, theta)
            diagnostics["actor_grad_clipped_updates"] += int(np.any(np.abs(actor_gradient) > cfg.actor_grad_clip))
            candidate_v = v + learning_rate(step, cfg.actor_lr) * np.clip(
                actor_gradient, -cfg.actor_grad_clip, cfg.actor_grad_clip)
            bounds = np.asarray([cfg.score_log_precision_bound, cfg.score_linear_bound, cfg.score_linear_bound])
            diagnostics["actor_parameter_clipped_updates"] += int(np.any(np.abs(candidate_v) > bounds))
            v = np.clip(candidate_v, -bounds, bounds)
            diagnostics["actor_updates"] += 1

            # Exact conditional expected integral, not a sampled-path integral.
            cumulative_reward += conditional_reward_integral(x, action, duration)
            legacy_reward += duration * reward
            require_finite(v, cumulative_reward, legacy_reward)
            elapsed, x = new_time, next_x
            stats.add(proposal, duration, cfg.dt)
            progress.update(steps=step, physical_time=elapsed)
            diagnostics["max_abs_state"] = max(diagnostics["max_abs_state"], abs(x))
            diagnostics["max_abs_action"] = max(diagnostics["max_abs_action"], abs(action))
            while next_checkpoint < cfg.checkpoints and elapsed >= trace["checkpoint_times"][next_checkpoint]:
                snapshot(trace, next_checkpoint, elapsed, cumulative_reward, legacy_reward,
                         theta, v, reference)
                next_checkpoint += 1


def evaluation_indices(cfg: Config) -> np.ndarray:
    start = math.ceil((1.0 - cfg.eval_tail_fraction) * (cfg.checkpoints - 1))
    count = min(cfg.eval_snapshots, cfg.checkpoints - start)
    return np.unique(np.rint(np.linspace(start, cfg.checkpoints - 1, count)).astype(int))


def evaluate_episode(v: np.ndarray, cfg: Config, train_scheme: str, eval_scheme: str,
                     seed: int, checkpoint: int, episode: int, eval_id: int) -> tuple[float, int, float]:
    # Evaluation streams never overlap training streams. Common across algorithms.
    sampler = Sampler(eval_scheme, rng_for(seed, train_scheme, 100, checkpoint, episode, eval_id))
    actions = rng_for(seed, train_scheme, 101, checkpoint, episode, eval_id)
    states = rng_for(seed, train_scheme, 102, checkpoint, episode, eval_id)
    x = elapsed = reward_integral = 0.0
    steps = 0
    end = cfg.eval_burn_in + cfg.eval_horizon
    guard = math.ceil(end / (cfg.dt / 5.0)) + 4
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        while elapsed < end:
            if steps >= guard:
                raise RuntimeError("Evaluation sampler exceeded minimum-interval step guard")
            # Split intervals at burn-in and horizon; no terminal-value target is used.
            boundary = cfg.eval_burn_in if elapsed < cfg.eval_burn_in else end
            duration = min(sampler.draw() * cfg.dt / 5.0, boundary - elapsed)
            if duration <= 0:
                raise RuntimeError("Non-positive evaluation interval")
            action = action_at(v, x, float(actions.normal()))
            next_x = exact_state_transition(x, action, duration, float(states.normal()))
            if elapsed >= cfg.eval_burn_in:
                reward_integral += conditional_reward_integral(x, action, duration)
            require_finite(next_x, reward_integral)
            x = next_x
            elapsed = min(boundary, elapsed + duration)
            steps += 1
    return reward_integral / cfg.eval_horizon, steps, cfg.eval_horizon


def evaluate(trace: dict, cfg: Config, scheme: str, seed: int, data: dict) -> None:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, checkpoint in enumerate(data["checkpoint_indices"]):
            if not trace["valid"][checkpoint]:
                continue
            for j, eval_scheme in enumerate((scheme, "uniform")):
                for episode in range(cfg.eval_episodes):
                    reward, steps, horizon = evaluate_episode(
                        trace["score_v"][checkpoint], cfg, scheme, eval_scheme,
                        seed, int(checkpoint), episode, j)
                    data["rewards"][i, j, episode] = reward
                    data["episode_steps"][i, j, episode] = steps
                    data["episode_times"][i, j, episode] = horizon


def run_job(job: dict) -> dict:
    cfg = Config(**job["config"])
    scheme, algorithm, seed = job["scheme"], job["algorithm"], job["seed"]
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {k: job[k] for k in ("scheme", "algorithm", "seed", "config_hash")}
    metadata.update(status="running", steps=0, physical_time=0.0)
    metadata["environment"] = {
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
    }
    atomic_json(directory / "run.json", metadata)
    start = time.perf_counter()
    trace = initialize_trace(cfg)
    stats = SamplingStats()
    diagnostics = {name: 0 for name in (
        "floor_active_steps", "critic_grad_clipped_updates", "critic_parameter_clipped_updates",
        "critic_updates", "actor_target_clipped_updates", "actor_grad_clipped_updates",
        "actor_parameter_clipped_updates", "actor_updates",
    )}
    diagnostics.update(max_abs_state=0.0, max_abs_action=0.0)
    indices = evaluation_indices(cfg)
    evaluation = {
        "checkpoint_indices": indices,
        "checkpoint_times": trace["checkpoint_times"][indices].copy(),
        "actual_times": np.full(indices.size, np.nan),
        "schemes": np.asarray(["matched", "uniform"]),
        "rewards": np.full((indices.size, 2, cfg.eval_episodes), np.nan),
        "episode_steps": np.full((indices.size, 2, cfg.eval_episodes), np.nan),
        "episode_times": np.full((indices.size, 2, cfg.eval_episodes), np.nan),
    }
    stage = "training"
    try:
        train(cfg, scheme, algorithm, seed, trace, diagnostics, stats, metadata)
        stage = "evaluation"
        evaluation["actual_times"] = trace["actual_times"][indices].copy()
        evaluate(trace, cfg, scheme, seed, evaluation)
        require_finite(evaluation["rewards"])
        metadata["status"] = "completed"
    except (ArithmeticError, RuntimeError, ValueError) as error:
        metadata.update(status="failed", failure_stage=stage,
                        failure=f"{type(error).__name__}: {error}")
    finally:
        metadata.update(wall_seconds=time.perf_counter() - start,
                        sampling=stats.result(), diagnostics=diagnostics)
        atomic_npz(directory / "trace.npz", **trace)
        atomic_npz(directory / "evaluation.npz", **evaluation)
        atomic_json(directory / "run.json", metadata)
    return metadata


def source_hashes() -> dict:
    directory = Path(__file__).resolve().parent
    names = ("run_experiments.py", "math_utils.py", "summarize.py", "requirements.txt")
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}


def can_skip(directory: Path, config_hash: str) -> bool:
    path = directory / "run.json"
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if record.get("config_hash") != config_hash:
        raise ValueError(f"Configuration mismatch: {directory}")
    if record.get("status") != "completed":
        return False
    # Never trust a completed JSON alone after an interrupted file copy.
    try:
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            if not bool(trace["valid"][-1]):
                return False
        with np.load(directory / "evaluation.npz", allow_pickle=False) as data:
            return bool(np.all(np.isfinite(data["rewards"])))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results_lq_robustness"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--total-time", type=float, default=10000.0)
    parser.add_argument("--checkpoints", type=int, default=101)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-horizon", type=float, default=20.0)
    parser.add_argument("--eval-burn-in", type=float, default=5.0)
    parser.add_argument("--eval-snapshots", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="Skip completed jobs; rerun failed/interrupted jobs")
    parser.add_argument("--describe-only", action="store_true", help="Print protocol; do not create results or train")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        from summarize import summarize_output
        summarize_output(args.output_dir.resolve())
        return 0
    cfg = Config(dt=args.dt, total_time=args.total_time, checkpoints=args.checkpoints,
                 eval_episodes=args.eval_episodes, eval_horizon=args.eval_horizon,
                 eval_burn_in=args.eval_burn_in, eval_snapshots=args.eval_snapshots)
    cfg.validate()
    if args.workers < 1 or any(seed < 0 for seed in args.seeds):
        parser.error("workers must be positive and seeds nonnegative")
    if any(len(v) != len(set(v)) for v in (args.algorithms, args.schemes, args.seeds)):
        parser.error("Duplicate algorithms, schemes or seeds are not allowed")
    protocol = {
        "protocol_version": 1, "config": asdict(cfg),
        "algorithms": args.algorithms, "schemes": args.schemes, "seeds": args.seeds,
        "distributions": describe_distributions(cfg.dt), "sources": source_hashes(),
        "reward_definition": "time average of exact conditional expected unregularized reward integrals",
        "reference_interpretation": "error relative to continuous-time optimal Q*, including policy mismatch",
        "action_protocol": "resample stationary conditional Gaussian each decision; hold action constant",
        "state_transition": "exact conditional OU transition for A=-1,B=C=0,D=1",
        "terminal_rule": "truncate final interval to physical horizon; bootstrap continues at training budget cutoff",
        "checkpoint_rule": "first completed transition at/after requested time; record actual time",
        "evaluation_rule": "freeze parameters at five last-20%-window checkpoints; matched and uniform laws",
        "rng": "NumPy default_rng/PCG64; SeedSequence streams independent of algorithm and worker order",
        "failure_rule": "record non-finite runs as failed; never replace non-finite values with finite numbers",
    }
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if args.describe_only:
        print(json.dumps({**protocol, "config_hash": digest}, indent=2))
        return 0
    output = args.output_dir.resolve()
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume:
            parser.error("Output already exists. Use --resume or choose a new directory")
        if existing.get("config_hash") != digest:
            parser.error("Protocol or source code changed. Choose a new output directory")
    else:
        if output.exists() and any(output.iterdir()):
            parser.error("Refusing to use a nonempty directory without a manifest")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, {
            **protocol, "config_hash": digest,
            "environment": {"python": sys.version, "numpy": np.__version__,
                            "platform": platform.platform(), "logical_cpus": os.cpu_count()},
        })
    jobs = []
    for scheme in args.schemes:
        for algorithm in args.algorithms:
            for seed in args.seeds:
                directory = output / "runs" / scheme / algorithm / f"seed_{seed}"
                if args.resume and can_skip(directory, digest):
                    print(f"[skip] {scheme} {algorithm} seed={seed}", flush=True)
                    continue
                jobs.append({"config": asdict(cfg), "scheme": scheme, "algorithm": algorithm,
                             "seed": seed, "directory": str(directory), "config_hash": digest})
    print(f"Queued {len(jobs)} runs with {args.workers} worker(s). Output: {output}", flush=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))
    try:
        futures = {executor.submit(run_job, job): job for job in jobs}
        for number, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
                failures += result["status"] != "completed"
                print(f"[{number}/{len(jobs)}] {job['scheme']} {job['algorithm']} seed={job['seed']} "
                      f"{result['status']} steps={result['steps']} time={result['wall_seconds']:.1f}s", flush=True)
            except Exception as error:
                failures += 1
                print(f"[worker error] {job['directory']}: {error}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("Interrupted: completed runs can be skipped with --resume. Running workers may finish first.", file=sys.stderr)
        for future in futures:
            future.cancel()
        return 130
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    if not args.no_summary:
        from summarize import summarize_output
        summarize_output(output)
    return 1 if failures else 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
