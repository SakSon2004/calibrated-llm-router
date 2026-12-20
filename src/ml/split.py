from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CHEAP = "mistralai/mistral-7b-chat"
STRONG = "gpt-4-1106-preview"


def main():
    df = pd.read_pickle(ROOT / "data/raw/routerbench_0shot.pkl")
    df = df.drop_duplicates(subset=["prompt"]).reset_index(drop=True)

    df["target"] = (df[CHEAP] >= df[STRONG]).astype(int)

    # drop tiny eval subsets (<10 rows) so 3-way stratification works
    counts = df["eval_name"].value_counts()
    df = df[df["eval_name"].isin(counts[counts >= 10].index)].reset_index(drop=True)
    strat = df["eval_name"]

    train, temp, _, temp_strat = train_test_split(
        df, strat, test_size=0.3, random_state=42, stratify=strat
    )
    val, test = train_test_split(
        temp, test_size=0.5, random_state=42, stratify=temp_strat
    )

    out_dir = ROOT / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)

    print(f"train: {len(train)} (y=1: {train['target'].mean():.3f})")
    print(f"val: {len(val)} (y=1: {val['target'].mean():.3f})")
    print(f"test: {len(test)} (y=1: {test['target'].mean():.3f})")


if __name__ == "__main__":
    main()