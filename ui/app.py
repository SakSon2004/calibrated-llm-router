import os
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def check_health() -> bool:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        return resp.status_code == 200 and resp.json().get("status") == "ok"
    except requests.RequestException:
        return False


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pareto(api_url: str) -> pd.DataFrame:
    resp = requests.get(f"{api_url}/pareto", timeout=5)
    resp.raise_for_status()
    return pd.DataFrame(resp.json())


def plot_pareto(df: pd.DataFrame, row: pd.Series):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    ax.plot(df["total_cost"], df["accuracy"], color="#4DA6FF", linewidth=2)
    ax.scatter(
        [row["total_cost"]],
        [row["accuracy"]],
        color="#FF4B4B",
        s=55,
        zorder=5,
    )

    x_mid = (df["total_cost"].min() + df["total_cost"].max()) / 2
    x_offset = -42 if row["total_cost"] > x_mid else 8
    y_offset = -14 if row["accuracy"] > df["accuracy"].mean() else 8
    ax.annotate(
        f"t={row['threshold']:.2f}",
        xy=(row["total_cost"], row["accuracy"]),
        xytext=(x_offset, y_offset),
        textcoords="offset points",
        color="#FF4B4B",
        fontsize=9,
    )

    ax.set_xlabel("Total Cost ($)", color="#CCCCCC")
    ax.set_ylabel("Accuracy", color="#CCCCCC")
    ax.tick_params(colors="#CCCCCC")
    ax.grid(True, linestyle="--", alpha=0.2, color="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Calibrated LLM Router", layout="wide")
st.title("Calibrated LLM Router")
st.caption("Cost-quality routing between Mistral-7B-Chat and GPT-4-1106-Preview")

api_ok = check_health()
with st.sidebar:
    if api_ok:
        st.success("API connected")
    else:
        st.error("API unreachable")

    threshold = st.slider("Threshold", 0.00, 1.00, 0.52, 0.01)
    st.divider()
    st.subheader("Configuration")
    st.caption("Cheap model: `mistral-7b-chat`")
    st.caption("Strong model: `gpt-4-1106-preview`")
    st.caption("Calibrator: `Isotonic`")
    st.caption("OOD failsafe: `ASCII ratio < 0.70`")

col1, col2 = st.columns([1, 1.15], gap="large")

with col1:
    st.subheader("Live Routing")
    with st.container(border=True):
        prompt = st.text_area(
            "Prompt",
            height=150,
            placeholder="Enter a prompt to route...",
        )
        route_clicked = st.button(
            "Route Prompt",
            type="primary",
            use_container_width=True,
        )

    if route_clicked:
        if not prompt.strip():
            st.warning("Enter a prompt before routing.")
        else:
            try:
                resp = requests.post(
                    f"{API_URL}/route",
                    json={"prompt": prompt, "threshold": threshold},
                    timeout=30,
                )
                resp.raise_for_status()
                st.session_state["last_route"] = resp.json()
            except requests.RequestException as exc:
                st.error(f"Routing request failed: {exc}")

    result = st.session_state.get("last_route")
    if result is not None:
        with st.container(border=True):
            r1c1, r1c2 = st.columns(2)
            r1c1.metric("Selected Model", result["model"])
            r1c2.metric("Tier", result["tier"])

            r2c1, r2c2 = st.columns(2)
            r2c1.metric("Calibrated P(cheap)", f"{result['prob_cheap']:.3f}")
            r2c2.metric("Latency (ms)", f"{result['latency_ms']:.1f}")

            st.caption(
                f"Raw P(cheap): {result['raw_prob']:.3f} | "
                f"Threshold: {result['threshold']:.2f}"
            )
            if result["out_of_distribution"]:
                st.warning(
                    "Out-of-distribution prompt (ASCII ratio < 0.70). "
                    "Force-routed to gpt-4-1106-preview."
                )

with col2:
    st.subheader("Cost vs. Quality Pareto Frontier")
    with st.container(border=True):
        try:
            pareto_df = fetch_pareto(API_URL)
            if pareto_df.empty:
                st.text("No Pareto curve data returned.")
            else:
                idx = (pareto_df["threshold"] - threshold).abs().idxmin()
                row = pareto_df.loc[idx]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{row['accuracy']:.4f}")
                m2.metric("Acc Retained", f"{row['acc_retained_pct']:.1f}%")
                m3.metric("Cost Saved", f"{row['cost_saved_pct']:.1f}%")
                m4.metric("Cheap Rate", f"{row['cheap_rate']:.1%}")

                fig = plot_pareto(pareto_df, row)
                st.pyplot(fig)
                plt.close(fig)
        except requests.RequestException as exc:
            st.error(f"Could not load Pareto curve: {exc}")
