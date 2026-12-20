from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHEAP = "mistralai/mistral-7b-chat"
STRONG = "gpt-4-1106-preview"
THRESHOLD = 0.52


def main():
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    test["prob_cheap"] = np.load(ROOT / "data/processed/features/test_probs_cal.npy")
    test["routed_cheap"] = test["prob_cheap"] >= THRESHOLD

    # false positives: router sent to cheap model, but strong model was strictly better
    fp = test[test["routed_cheap"] & (test["target"] == 0)].copy()
    routed_total = int(test["routed_cheap"].sum())

    print(f"threshold={THRESHOLD} | routed cheap: {routed_total} | false positives: {len(fp)} ({len(fp)/max(routed_total, 1):.1%})\n")

    print("top failure domains:")
    print(fp["eval_name"].value_counts().head(10).to_string())

    print("\ntop 5 most confident mistakes:")
    worst = fp.sort_values("prob_cheap", ascending=False).head(5)
    for _, row in worst.iterrows():
        snippet = str(row["prompt"]).replace("\n", " ")[:140]
        print(f"- [{row['eval_name']}] p={row['prob_cheap']:.3f} | cheap={row[CHEAP]:.2f}, strong={row[STRONG]:.2f} | \"{snippet}...\"")


if __name__ == "__main__":
    main()