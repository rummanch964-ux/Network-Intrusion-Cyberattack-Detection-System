"""One-click launcher for the AegisFlow Web Application (http://127.0.0.1:8000)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

if __name__ == "__main__":
    subprocess.run([PYTHON, str(ROOT / "web" / "server.py")], cwd=str(ROOT), check=True)
