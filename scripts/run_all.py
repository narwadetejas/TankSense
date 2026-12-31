"""Cross-platform one-command pipeline runner (Windows-friendly equivalent of `make all`).

Usage:
    python scripts/run_all.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    py = sys.executable
    _run([py, "-m", "tanksense.sim.scenarios", "--split", "val", "--n-leak", "30", "--n-none", "30", "--seed", "101"])
    _run([py, "-m", "tanksense.sim.scenarios", "--split", "test", "--n-leak", "100", "--n-none", "100", "--seed", "11"])
    _run([py, "-m", "tanksense.eval.run_eval"])
    _run([py, "-m", "pytest"])
    print("\nAll done! Launch the dashboard with:\n  python -m streamlit run app/main.py")


if __name__ == "__main__":
    main()
