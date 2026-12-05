"""Convenience launcher: run this file to open the Streamlit NIDS Dashboard."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

if __name__ == "__main__":
    subprocess.run(
        [PYTHON, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py")],
        cwd=str(ROOT),
        check=True,
    )
