"""Download the CIC-DDoS2019 dataset (curated 12-class / 15-column split on Hugging Face).

    python scripts/download_data.py [--force]

Original source: Canadian Institute for Cybersecurity, University of New Brunswick
https://www.unb.ca/cic/datasets/ddos-2019.html
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import download_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    download_dataset(force=ap.parse_args().force)
