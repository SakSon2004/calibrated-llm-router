# Calibrated LLM Router

A cost-quality routing system that predicts whether a cheap LLM (`mistralai/mistral-7b-chat`) can match a strong LLM (`gpt-4-1106-preview`) on a given prompt before inference, using calibrated probabilities and a configurable Pareto threshold.

Trained and evaluated on [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) (`routerbench_0shot.pkl`), then served via FastAPI and a Streamlit evaluation dashboard.

## Problem Formulation

Given an incoming prompt $x$, predict:

$$y = \mathbb{I}(\text{score}_{\text{cheap}}(x) \ge \text{score}_{\text{strong}}(x))$$

At inference time, a prompt is routed to the cheap model if the calibrated probability $\hat{p}(y=1 \mid x) \ge \tau$, and to the strong model otherwise. Sweeping $\tau \in [0, 1]$ traces the cost-quality Pareto frontier.

## Results (Held-Out Test Set, n = 5,472)

### 1. Baselines

| Policy                               | Accuracy | Total Cost ($) | Cheap Rate |
| :----------------------------------- | :------: | :------------: | :--------: |
| Always Cheap (`mistral-7b-chat`)     |  0.3120  |     $0.25      |   100.0%   |
| Random 50/50                         |  0.5413  |     $8.95      |   51.1%    |
| Always Strong (`gpt-4-1106-preview`) |  0.7776  |     $17.98     |    0.0%    |
| Oracle (Upper Bound)                 |  0.8108  |     $11.20     |   41.9%    |

### 2. Feature & Model Ablation

Features combine 10 lexical signals (length, word/line counts, digit/uppercase ratios, code/math regex markers, MCQ indicators) with 384-dim `all-MiniLM-L6-v2` embeddings.

| Model                          |  Val AUC   |  Test AUC  | Brier Score |  Log Loss  |
| :----------------------------- | :--------: | :--------: | :---------: | :--------: |
| Logistic Regression (Combined) |   0.5702   |   0.5700   |   0.2398    |   0.6728   |
| LightGBM (Lexical Only)        |   0.5761   |   0.5758   |   0.2366    |   0.6656   |
| LightGBM (Embeddings Only)     |   0.5794   |   0.5834   |   0.2352    |   0.6624   |
| **LightGBM (Combined)**        | **0.5899** | **0.5913** | **0.2352**  | **0.6626** |

### 3. Probability Calibration

Fit on the validation split (`n = 5,472`) and evaluated on test:

| Method                   |    ECE     | Brier Score |  Log Loss  |
| :----------------------- | :--------: | :---------: | :--------: |
| Raw LightGBM             |   0.0150   |   0.2352    |   0.6626   |
| Platt Scaling (Log-Odds) |   0.0092   |   0.2350    |   0.6620   |
| **Isotonic Regression**  | **0.0073** | **0.2353**  | **0.6644** |

### 4. Operating Points (Pareto Frontier)

| Threshold ($\tau$) | Accuracy | Acc Retained | Total Cost ($) | Cost Saved | Cheap Rate |
| :----------------: | :------: | :----------: | :------------: | :--------: | :--------: |
|        0.43        |  0.7224  |    92.9%     |     $15.19     |   15.5%    |   16.3%    |
|        0.52        |  0.7624  |    98.0%     |     $16.44     |    8.5%    |    6.3%    |

## Error Analysis & OOD Guardrail

Inspecting false positives at $\tau = 0.52$ (111 mistakes out of 346 prompts routed cheap):

- **Primary OOD failure:** All 5 of the most confident mistakes ($\hat{p} \in [0.867, 1.000]$) were Chinese prompts (`chinese-lantern-riddles`, `Chinese_character_riddles`, `chinese_idioms`, `chinese_shi_jing`). `all-MiniLM-L6-v2` is English-only, and whitespace/uppercase lexical features break on CJK text, pushing those prompts out-of-distribution.
- **Hard English domains:** Commonsense reasoning (`winogrande`, 39 errors) and Python code generation (`mbpp`, 21 errors) account for over half of English false positives.
- **Mitigation in API:** `src/api/router_service.py` checks the prompt's ASCII character ratio and force-routes prompts below `0.70` directly to `gpt-4-1106-preview` while flagging `out_of_distribution: true`.

## Repository Structure

```text
src/
  ml/
    split.py            # deduplication and stratified train/val/test split
    baselines.py        # always-cheap, always-strong, random, oracle -> MLflow
    features.py         # lexical features + all-MiniLM-L6-v2 embeddings
    train.py            # logreg & lgbm ablation -> MLflow
    calibrate.py        # platt & isotonic calibration -> MLflow
    pareto.py           # threshold sweep and pareto_curve.csv
    error_analysis.py   # domain breakdown and top confident mistakes
  api/
    router_service.py   # artifact loader, calibration, OOD failsafe
    main.py             # FastAPI endpoints (/health, /route, /pareto)
ui/
  app.py                # Streamlit evaluation dashboard
tests/
  test_api.py           # FastAPI TestClient suite
```
