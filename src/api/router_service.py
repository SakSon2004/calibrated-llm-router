from dataclasses import dataclass
from pathlib import Path
import time
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.ml.features import MODEL_NAME, extract_lexical

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/lgbm_router.joblib"
CALIBRATOR_PATH = ROOT / "models/calibrator.joblib"
CHEAP_MODEL = "mistralai/mistral-7b-chat"
STRONG_MODEL = "gpt-4-1106-preview"
DEFAULT_THRESHOLD = 0.52
OOD_ASCII_RATIO = 0.7


@dataclass
class RouterArtifacts:
    encoder: SentenceTransformer
    model: object
    calibrator: object


_artifacts: RouterArtifacts | None = None


def get_artifacts() -> RouterArtifacts:
    global _artifacts
    if _artifacts is None:
        _artifacts = RouterArtifacts(
            encoder=SentenceTransformer(MODEL_NAME),
            model=joblib.load(MODEL_PATH),
            calibrator=joblib.load(CALIBRATOR_PATH),
        )
    return _artifacts


def calibrate_prob(calibrator, raw_prob: float) -> float:
    # calibrate.py fits Platt scaling on clipped log-odds, isotonic on raw probs.
    if isinstance(calibrator, LogisticRegression):
        clipped = np.clip(raw_prob, 1e-6, 1 - 1e-6)
        logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return float(calibrator.predict_proba(logit)[0, 1])
    return float(np.clip(calibrator.predict(np.array([raw_prob]))[0], 0.0, 1.0))


def _ascii_ratio(text: str) -> float:
    if not text:
        return 1.0
    return sum(ord(ch) < 128 for ch in text) / len(text)


def predict_route(prompt: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
    t0 = time.perf_counter()
    art = get_artifacts()

    x_lex = extract_lexical([prompt])
    x_emb = art.encoder.encode([prompt], normalize_embeddings=True).astype(np.float32)
    # Match train.py column order: lexical features first, embeddings second.
    x = np.hstack([x_lex, x_emb])

    raw_prob = float(art.model.predict_proba(x)[0, 1])
    prob_cheap = calibrate_prob(art.calibrator, raw_prob)
    out_of_distribution = _ascii_ratio(prompt) < OOD_ASCII_RATIO

    # Fail safe to the strong model on non-English/OOD prompts.
    is_cheap = (not out_of_distribution) and (prob_cheap >= threshold)

    return {
        "model": CHEAP_MODEL if is_cheap else STRONG_MODEL,
        "tier": "cheap" if is_cheap else "strong",
        "prob_cheap": prob_cheap,
        "raw_prob": raw_prob,
        "threshold": float(threshold),
        "out_of_distribution": out_of_distribution,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }
