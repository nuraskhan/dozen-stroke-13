"""Refit the Week 3 best model and save it for the Streamlit app.

Run from this folder:   python train_model.py
Writes model.joblib (pipeline + threshold + metrics). Re-run it whenever the
library versions in requirements.txt change.
"""
import joblib

from stroke_model import MODEL_PATH, train_bundle

if __name__ == "__main__":
    bundle = train_bundle()
    m = bundle["metrics"]
    print("Model:", bundle["model_name"], "| scikit-learn", bundle["sklearn_version"])
    print(f"Decision threshold used: {bundle['threshold']:.3f} (Week 3 value); "
          f"recomputed from out-of-fold predictions here: {m['oof_threshold_recomputed']:.3f}")
    print(f"Test PR-AUC  = {m['test_pr_auc']:.3f}   [Week 3: 0.212]")
    print(f"Test ROC-AUC = {m['test_roc_auc']:.3f}   [Week 3: 0.832]")
    print(f"Test strokes caught = {m['test_strokes_caught']} of {m['test_strokes']}   [Week 3: 22 of 50]")
    print(f"Test false alarms = {m['test_false_alarms']}   [Week 3: 73]")
    print(f"Test precision = {m['test_precision']:.3f}   [Week 3: 0.232]")
    joblib.dump(bundle, MODEL_PATH)
    print("Saved ->", MODEL_PATH)
