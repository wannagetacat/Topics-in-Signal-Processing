"""Run the validation test-suite on one GPU and charge its wall time to the budget ledger.

python scripts/run_tests.py            # all tests
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fewstep.runlog import gpu_session  # noqa: E402


def main():
    out = ROOT / "results" / "stageA"
    out.mkdir(parents=True, exist_ok=True)
    with gpu_session("A", "pytest-validation"):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests"),
                            f"--junitxml={out / 'pytest_junit.xml'}"] + sys.argv[1:], cwd=ROOT)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
