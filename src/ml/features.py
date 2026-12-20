from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "all-MiniLM-L6-v2"

CODE_RE = re.compile(r"```|\bdef\b|\bimport\b|\bclass\b|\breturn\b|[{};]")
MATH_RE = re.compile(r"[=+\-*/^]|\\frac|\\sum|\\int|\$")


def extract_lexical(prompts):
    rows = []
    for text in prompts:
        s = str(text)
        n_chars = max(len(s), 1)
        words = s.split()
        n_words = max(len(words), 1)

        rows.append([
            len(s),
            len(words),
            sum(len(w) for w in words) / n_words,
            s.count("\n") + 1,
            sum(c.isdigit() for c in s) / n_chars,
            sum(c.isupper() for c in s) / n_chars,
            s.count("?"),
            len(CODE_RE.findall(s)),
            len(MATH_RE.findall(s)),
            int("choices" in s.lower() or "\na." in s.lower() or "\na)" in s.lower()),
        ])
    return np.asarray(rows, dtype=np.float32)


def main():
    out_dir = ROOT / "data/processed/features"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {MODEL_NAME}...")
    encoder = SentenceTransformer(MODEL_NAME)

    for split in ["train", "val", "test"]:
        t0 = time.perf_counter()
        df = pd.read_parquet(ROOT / f"data/processed/{split}.parquet")
        prompts = df["prompt"].tolist()

        x_lex = extract_lexical(prompts)
        x_emb = encoder.encode(
            prompts,
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        np.save(out_dir / f"{split}_lex.npy", x_lex)
        np.save(out_dir / f"{split}_emb.npy", x_emb)
        np.save(out_dir / f"{split}_y.npy", df["target"].to_numpy(dtype=np.int32))

        dt = time.perf_counter() - t0
        print(f"{split}: lex={x_lex.shape}, emb={x_emb.shape} ({dt:.1f}s)")


if __name__ == "__main__":
    main()