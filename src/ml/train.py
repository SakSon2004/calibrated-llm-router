from pathlib import Path
import joblib
import lightgbm as lgb
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "data/processed/features"
MODEL_DIR = ROOT / "models"


def load_split(name):
    lex = np.load(FEAT_DIR / f"{name}_lex.npy")
    emb = np.load(FEAT_DIR / f"{name}_emb.npy")
    y = np.load(FEAT_DIR / f"{name}_y.npy")
    return lex, emb, y


def eval_probs(y_true, probs):
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "log_loss": float(log_loss(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
    }


def main():
    tr_lex, tr_emb, y_tr = load_split("train")
    va_lex, va_emb, y_va = load_split("val")
    te_lex, te_emb, y_te = load_split("test")

    tr_all = np.hstack([tr_lex, tr_emb])
    va_all = np.hstack([va_lex, va_emb])
    te_all = np.hstack([te_lex, te_emb])

    mlflow.set_experiment("llm-router-models")
    MODEL_DIR.mkdir(exist_ok=True)

    runs = [
        ("logreg_combined", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), tr_all, va_all, te_all),
        ("lgbm_lex_only", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), tr_lex, va_lex, te_lex),
        ("lgbm_emb_only", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), tr_emb, va_emb, te_emb),
        ("lgbm_combined", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), tr_all, va_all, te_all),
    ]

    for name, model, x_tr, x_va, x_te in runs:
        if isinstance(model, lgb.LGBMClassifier):
            model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
        else:
            model.fit(x_tr, y_tr)

        va_p = model.predict_proba(x_va)[:, 1]
        te_p = model.predict_proba(x_te)[:, 1]
        va_m = eval_probs(y_va, va_p)
        te_m = eval_probs(y_te, te_p)

        with mlflow.start_run(run_name=name):
            mlflow.log_metrics({f"val_{k}": v for k, v in va_m.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in te_m.items()})

        print(f"{name}: val_auc={va_m['roc_auc']:.4f} | test_auc={te_m['roc_auc']:.4f}, brier={te_m['brier']:.4f}, logloss={te_m['log_loss']:.4f}")

        if name == "lgbm_combined":
            joblib.dump(model, MODEL_DIR / "lgbm_router.joblib")
            np.save(FEAT_DIR / "val_probs_raw.npy", va_p)
            np.save(FEAT_DIR / "test_probs_raw.npy", te_p)


if __name__ == "__main__":
    main()