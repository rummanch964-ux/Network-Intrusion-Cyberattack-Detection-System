"""Convenience launcher: run this file to start the AegisFlow Web Application."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

if __name__ == "__main__":
    subprocess.run([PYTHON, str(ROOT / "web" / "server.py")], cwd=str(ROOT), check=True)
