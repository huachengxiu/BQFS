"""Run unit tests and tiny pipeline checks; never starts full paper runs."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def main():
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(arguments):
        print("\n>>> python " + " ".join(map(str, arguments)), flush=True)
        subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, env=env, check=True)

    run(["-m", "unittest", "discover", "-s", "comparison_uniform_irregular", "-p", "test_*.py", "-v"])
    run(["-m", "unittest", "discover", "-s", "controlled_holding_time", "-p", "test_*.py", "-v"])
    with tempfile.TemporaryDirectory(prefix="bqfs_lq_smoke_") as temporary:
        outputs = Path(temporary)
        run(["comparison_uniform_irregular/lq_qfs_dcs_cqsm.py", "--smoke", "--no-plot", "--quiet",
             "--output-dir", outputs / "comparison"])
        run(["comparison_uniform_irregular/report_results.py", "--input-dir", outputs / "comparison", "--no-plot"])
        run(["controlled_holding_time/run_experiments.py", "--schemes", "uniform", "--algorithms", "BQFS", "QFS",
             "--seeds", "0", "--total-time", "1", "--checkpoints", "3", "--eval-snapshots", "1",
             "--eval-episodes", "1", "--eval-horizon", "0.2", "--eval-burn-in", "0", "--workers", "1",
             "--no-summary", "--output-dir", outputs / "controlled"])
    print("\nAll unit tests and short pipeline checks passed. No full paper experiments were run.")


if __name__ == "__main__":
    main()
