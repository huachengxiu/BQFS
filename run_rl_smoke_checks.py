"""Run the eight-algorithm regression suite without starting full experiments."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="bqfs-tests-") as temp:
        env = dict(os.environ, MUJOCO_GL="disable", MPLBACKEND="Agg", MPLCONFIGDIR=temp,
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
                       cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
