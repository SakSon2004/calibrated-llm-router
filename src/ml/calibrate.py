from pathlib import Path
import joblib
import mlflow
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "data/processed/features"
MODEL_DIR = ROOT / "models"


def compute_ece(y_true, probs, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - probs[mask].mean())
    return float(ece)


def eval_cal(y_true, probs):
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    return {
        "ece": compute_ece(y_true, p),
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p)),
    }


def main():
    y_va = np.load(FEAT_DIR / "val_y.npy")
    y_te = np.load(FEAT_DIR / "test_y.npy")
    p_va = np.load(FEAT_DIR / "val_probs_raw.npy")
    p_te = np.load(FEAT_DIR / "test_probs_raw.npy")

    # platt scaling on log-odds
    va_logit = np.log(np.clip(p_va, 1e-6, 1 - 1e-6) / (1 - np.clip(p_va, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    te_logit = np.log(np.clip(p_te, 1e-6, 1 - 1e-6) / (1 - np.clip(p_te, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt = LogisticRegression().fit(va_logit, y_va)
    p_te_platt = platt.predict_proba(te_logit)[:, 1]

    # isotonic regression
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_va, y_va)
    p_te_iso = iso.predict(p_te)

    mlflow.set_experiment("llm-router-calibration")
    results = {
        "raw": p_te,
        "platt": p_te_platt,
        "isotonic": p_te_iso,
    }

    best_name, best_ece = None, 1.0
    for name, probs in results.items():
        m = eval_cal(y_te, probs)
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics(m)
        print(f"{name:8s}: ece={m['ece']:.4f}, brier={m['brier']:.4f}, logloss={m['log_loss']:.4f}")
        if m["ece"] < best_ece:
            best_name, best_ece = name, m["ece"]

    print(f"best calibrator: {best_name}")
    if best_name == "platt":
        joblib.dump(platt, MODEL_DIR / "calibrator.joblib")
        np.save(FEAT_DIR / "test_probs_cal.npy", p_te_platt)
    elif best_name == "isotonic":
        joblib.dump(iso, MODEL_DIR / "calibrator.joblib")
        np.save(FEAT_DIR / "test_probs_cal.npy", p_te_iso)
    else:
        np.save(FEAT_DIR / "test_probs_cal.npy", p_te)


if __name__ == "__main__":
    main()