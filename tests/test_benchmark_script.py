import subprocess
import sys
from pathlib import Path


def test_pitch_sol_benchmark_script_help_runs():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "benchmark_pitch_sol.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "ET212 Pitch Sol" in completed.stdout
    assert "--fit-mode" in completed.stdout
