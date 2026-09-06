"""
One-command setup + training orchestrator for the SeizeIT2 Epilepsy CDSS.

    python scripts/train.py

Runs the whole accuracy pipeline end-to-end:
  1. Checks Python dependencies,
  2. Ensures the real SeizeIT2 dataset is present (downloads from OpenNeuro if missing),
  3. Extracts features from the EEG segments in parallel across CPU cores with disk caching,
  4. Trains + compares models with participant-disjoint splits, calibrates the best, and
  5. Evaluates on the held-out test participants.
"""
from __future__ import annotations

import os
import sys
import argparse
import importlib.util
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if sys.path and sys.path[0] in (SCRIPT_DIR, ROOT, "", "."):
    sys.path.pop(0)
sys.path.insert(0, ROOT)

REQUIRED = {
    "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
    "sklearn": "scikit-learn", "joblib": "joblib",
    "xgboost": "xgboost",
    "pywt": "PyWavelets",
    "flask": "Flask",
    "requests": "requests",
    "mne": "mne",
    "reportlab": "reportlab",
}
OPTIONAL = {
    "torch": "torch",
    "shap": "shap", "lime": "lime",
}


def _hr(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def _check_deps(install: bool, include_deep: bool = False):
    _hr("STEP 1/4  Dependencies")
    missing_req, missing_opt = [], []
    for mod, pkg in REQUIRED.items():
        try:
            __import__(mod)
            print(f"  [ ok ] {pkg}")
        except Exception:
            missing_req.append(pkg)
            print(f"  [MISS] {pkg}  (required)")
    for mod, pkg in OPTIONAL.items():
        try:
            available = importlib.util.find_spec(mod) is not None
        except (ImportError, AttributeError, ValueError):
            available = False
        if available:
            print(f"  [ ok ] {pkg}")
        else:
            missing_opt.append(pkg)
            print(f"  [ -- ] {pkg}  (optional)")

    if include_deep and "torch" in missing_opt:
        missing_opt.remove("torch")
        missing_req.append("torch")

    to_install = missing_req + (missing_opt if install else [])
    if to_install and install:
        print(f"\n  Installing: {', '.join(to_install)}")
        subprocess.run([sys.executable, "-m", "pip", "install", *to_install], check=True)
    elif missing_req:
        print("\n  Missing REQUIRED packages. Re-run with --install, or:")
        print(f"    pip install {' '.join(missing_req)}")
        sys.exit(1)


def _ensure_data():
    _hr("STEP 2/4  SeizeIT2 Dataset")
    import config
    from data.load_dataset import load_eeg_segments
    from data.dataset_registry import dataset_catalog, seizeit2_subjects

    subjects = [s for s in seizeit2_subjects() if s["local_ready"]]
    if not subjects:
        raise RuntimeError("No local SeizeIT2 recordings found in data/seizeit2.")

    _, labels, _, groups, source = load_eeg_segments(verbose=False)
    print(f"  Source       : {source}")
    print(f"  Segments     : {len(labels)}  "
          f"(seizure={int(sum(labels))}, non-seizure={len(labels) - int(sum(labels))})")
    print(f"  Participants : {len(set(groups.tolist()))}")

    from webapp import db
    db.init_db()
    print("  Connected datasets:")
    for item in dataset_catalog():
        print(f"    {item['name']}: {item['status']}")


def _train(args):
    _hr("STEP 3/4  Feature extraction (chunked) + training")
    import config
    from src.models.train import train_and_evaluate
    if args.force_extract:
        _clear_feature_cache()
    meta = train_and_evaluate(verbose=True, include_deep=args.deep,
                              chunk_size=args.chunk_size, n_jobs=args.jobs,
                              max_subjects=getattr(args, "max_subjects", config.MAX_DATASET_SUBJECTS))
    return meta


def _clear_feature_cache():
    import config
    cache = os.path.join(config.MODELS_DIR, "cache")
    if os.path.isdir(cache):
        for f in os.listdir(cache):
            path = os.path.join(cache, f)
            if os.path.isfile(path):
                os.remove(path)
        print("  [cache] cleared feature cache (forced re-extraction).")


def _summary(meta):
    _hr("STEP 4/4  Result  —  participant-disjoint performance")
    tm = meta["test_metrics"]
    print(f"  Deployed model : {meta['best_model']}")
    print(f"  Evaluation     : {meta['evaluation']}")
    print(f"  Data source    : {meta['data_source']}  "
          f"({meta['n_recordings']} participants)")
    print(f"  Threshold      : {meta['decision_threshold']} "
          f"({meta['operating_point']} policy; sensitivity target "
          f"{meta['sensitivity_target']})")
    print("  ---- held-out TEST participants (never seen in training) ----")
    print(f"    accuracy          : {tm['accuracy']:.4f}")
    print(f"    balanced accuracy : {tm['balanced_accuracy']:.4f}")
    print(f"    sensitivity       : {tm['sensitivity']:.4f}")
    print(f"    specificity       : {tm['specificity']:.4f}")
    print(f"    ROC-AUC / PR-AUC  : {tm.get('roc_auc')} / {tm['pr_auc']}")
    print(f"    Brier (calib.)    : {tm.get('brier')}")
    print("\n  Next:")
    print("    python scripts/demo.py      # end-to-end demo reports")
    print("    python webapp/app.py        # clinical web app -> http://127.0.0.1:5000")


def main():
    ap = argparse.ArgumentParser(description="SeizeIT2 CDSS setup + training")
    ap.add_argument("--deep", action="store_true",
                    help="also run diagnostic DL model comparisons")
    ap.add_argument("--chunk-size", type=int, default=512,
                    help="signals processed per chunk")
    ap.add_argument("--jobs", type=int, default=-1,
                    help="feature workers; -1 for all cores")
    ap.add_argument("--install", action="store_true", help="pip install missing deps")
    ap.add_argument("--force-extract", action="store_true", help="ignore feature cache")
    import config
    ap.add_argument("--max-subjects", type=int, default=config.MAX_DATASET_SUBJECTS,
                    help="maximum subjects to process (default: config.MAX_DATASET_SUBJECTS)")
    args = ap.parse_args()

    _check_deps(args.install, include_deep=args.deep)
    _ensure_data()
    meta = _train(args)
    _summary(meta)


if __name__ == "__main__":
    main()
