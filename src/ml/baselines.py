from pathlib import Path
import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHEAP = "mistralai/mistral-7b-chat"
STRONG = "gpt-4-1106-preview"


def eval_policy(df, route_cheap):
    scores = np.where(route_cheap, df[CHEAP], df[STRONG])
    costs = np.where(route_cheap, df[f"{CHEAP}|total_cost"], df[f"{STRONG}|total_cost"])
    return {
        "accuracy": float(scores.mean()),
        "total_cost": float(costs.sum()),
        "cheap_rate": float(route_cheap.mean()),
    }


def main():
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    rng = np.random.default_rng(42)

    policies = {
        "always_cheap": np.ones(len(test), dtype=bool),
        "always_strong": np.zeros(len(test), dtype=bool),
        "random_50_50": rng.random(len(test)) < 0.5,
        "oracle": test["target"].to_numpy(dtype=bool),
    }

    mlflow.set_experiment("llm-router-baselines")

    for name, mask in policies.items():
        metrics = eval_policy(test, mask)
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics(metrics)
        print(f"{name}: acc={metrics['accuracy']:.4f}, cost=${metrics['total_cost']:.4f}, cheap={metrics['cheap_rate']:.1%}")


if __name__ == "__main__":
    main()