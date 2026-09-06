"""
This is the One Command to setup SeizeIT2 Epilepsy CDSS.

    python setup.py

Runs the complete SeizeIT2 pipeline end-to-end:
  1. Checks Python dependencies,
  2. Ensures the real SeizeIT2 dataset is present (downloads from OpenNeuro if missing),
  3. Extracts features from the EEG segments with caching,
  4. Trains and calibrates models on participant-disjoint splits,
  5. Evaluates on held-out test participants.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from scripts.train import _check_deps, _clear_feature_cache, _ensure_data, _summary, _train


def main():
    ap = argparse.ArgumentParser(description="SeizeIT2 CDSS setup + training")
    ap.add_argument("--deep", action="store_true", help="also train DL models")
    ap.add_argument("--chunk-size", type=int, default=512, help="signals processed per chunk")
    ap.add_argument("--jobs", type=int, default=-1, help="feature workers")
    ap.add_argument("--install", action="store_true", help="pip install missing deps")
    ap.add_argument("--force-extract", action="store_true", help="ignore feature cache")
    import config
    ap.add_argument("--max-subjects", type=int, default=config.MAX_DATASET_SUBJECTS,
                    help="maximum subjects to process (default: config.MAX_DATASET_SUBJECTS)")
    args = ap.parse_args()

    _check_deps(args.install)
    _ensure_data()
    meta = _train(args)
    _summary(meta)


if __name__ == "__main__":
    main()
