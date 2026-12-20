from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHEAP = "mistralai/mistral-7b-chat"
STRONG = "gpt-4-1106-preview"


def main():
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    probs = np.load(ROOT / "data/processed/features/test_probs_cal.npy")

    cheap_score = test[CHEAP].to_numpy()
    strong_score = test[STRONG].to_numpy()
    cheap_cost = test[f"{CHEAP}|total_cost"].to_numpy()
    strong_cost = test[f"{STRONG}|total_cost"].to_numpy()

    base_acc = strong_score.mean()
    base_cost = strong_cost.sum()

    rows = []
    for t in np.linspace(0.0, 1.0, 101):
        route_cheap = probs >= t
        acc = np.where(route_cheap, cheap_score, strong_score).mean()
        cost = np.where(route_cheap, cheap_cost, strong_cost).sum()
        rows.append({
            "threshold": round(float(t), 2),
            "accuracy": float(acc),
            "acc_retained_pct": float(acc / base_acc * 100),
            "total_cost": float(cost),
            "cost_saved_pct": float((1 - cost / base_cost) * 100),
            "cheap_rate": float(route_cheap.mean()),
        })

    curve = pd.DataFrame(rows)
    out_path = ROOT / "data/processed/pareto_curve.csv"
    curve.to_csv(out_path, index=False)

    print(f"saved {len(curve)} points to {out_path.name}")
    print(f"baseline (always strong): acc={base_acc:.4f}, cost=${base_cost:.4f}\n")

    for target in [90.0, 95.0, 98.0]:
        valid = curve[curve["acc_retained_pct"] >= target]
        if valid.empty:
            continue
        best = valid.sort_values("total_cost").iloc[0]
        print(
            f">= {target:.0f}% acc retained -> t={best['threshold']:.2f} | "
            f"acc={best['accuracy']:.4f} ({best['acc_retained_pct']:.1f}%) | "
            f"cost=${best['total_cost']:.2f} (saved {best['cost_saved_pct']:.1f}%, cheap={best['cheap_rate']:.1%})"
        )


if __name__ == "__main__":
    main()