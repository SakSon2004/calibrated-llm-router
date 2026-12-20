"""Download, load, and summarize the RouterBench 0-shot dataset.

Usage:
    python src/ml/data_loader.py
    python src/ml/data_loader.py --force
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "withmartian/routerbench"
FILENAME = "routerbench_0shot.pkl"
# Anchor to repo root so the script works regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_routerbench(
    local_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    target_path = local_dir / FILENAME

    if target_path.exists() and not force:
        print(f"Found existing dataset at: {target_path}")
        return target_path

    print(f"Downloading {FILENAME} from dataset repo '{REPO_ID}'...")
    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        local_dir=local_dir,
        force_download=force,
    )
    resolved_path = Path(downloaded_path).resolve()
    print(f"Saved dataset to: {resolved_path}")
    return resolved_path


def load_routerbench(
    path: Path | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    dataset_path = (
        Path(path) if path is not None else download_routerbench(force=force_download)
    )
    data = pd.read_pickle(dataset_path)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame in {dataset_path}, got {type(data).__name__}."
        )
    return data


def print_eda_summary(df: pd.DataFrame) -> None:
    rows, cols = df.shape
    print("\n=== RouterBench 0-Shot EDA Summary ===")
    print(f"Shape: {rows:,} rows x {cols} columns")

    print(f"\nColumns ({cols}):")
    for col in df.columns:
        print(f"  - {col}")

    print("\nUnique eval_name domains:")
    if "eval_name" in df.columns:
        counts = df["eval_name"].value_counts(dropna=False).sort_index()
        print(f"  Total unique domains: {len(counts)}")
        for domain, count in counts.items():
            print(f"  - {domain}: {count:,}")
    else:
        print("  Column 'eval_name' not found in DataFrame.")

    missing = df.isna().sum()
    total_missing = int(missing.sum())
    missing_cols = missing[missing > 0].sort_values(ascending=False)
    print(f"\nMissing values (total cells: {total_missing:,}):")
    if missing_cols.empty:
        print("  None (no missing values across all columns).")
    else:
        print(f"  Columns with missing values: {len(missing_cols)}/{cols}")
        for col, count in missing_cols.items():
            pct = (count / rows) * 100 if rows > 0 else 0.0
            print(f"  - {col}: {int(count):,} ({pct:.2f}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and inspect the RouterBench 0-shot dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download routerbench_0shot.pkl even if it already exists locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_routerbench(force_download=args.force)
    print_eda_summary(df)


if __name__ == "__main__":
    main()
