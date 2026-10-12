"""Churn risk and retention decision demo.

Run locally:   streamlit run app/streamlit_app.py
This is a PORTFOLIO DEMO. It is trained on public data (or synthetic data) and the
economic assumptions are illustrative. It is not a production credit or retention tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from churn import business, config, explain, models  # noqa: E402
from churn.config import BusinessAssumptions  # noqa: E402

st.set_page_config(page_title="Customer churn: risk and retention decision", page_icon="📉", layout="wide")


@st.cache_resource(show_spinner="Loading trained model...")
def load_model_bundle() -> dict:
    return models.load_bundle(config.MODEL_BUNDLE_PATH)


def gbp(x: float) -> str:
    """Format money with the sign before the symbol: -28 -> '−£28'."""
    return f"{'−' if x < 0 else ''}£{abs(x):,.0f}"


def risk_band(p: float) -> str:
    if p < 0.2:
        return "Low"
    if p < 0.5:
        return "Medium"
    return "High"


def build_customer_frame(inputs: dict) -> pd.DataFrame:
    """One-row frame in the exact column order the model was trained on."""
    row = {k: inputs[k] for k in config.FEATURES}
    return pd.DataFrame([row], columns=list(config.FEATURES))


def sanitise(inputs: dict) -> dict:
    """Clip every numeric input to its plausible range so extreme values cannot break inference."""
    clean = dict(inputs)
    for col, (low, high) in config.VALID_RANGES.items():
        v = float(clean[col])
        if low is not None:
            v = max(v, low)
        if high is not None:
            v = min(v, high)
        clean[col] = v
    return clean


st.title("Customer churn: risk and recommended action")
st.caption("Enter a customer's details to see their churn risk and whether a retention offer is worth making.")

try:
    bundle = load_model_bundle()
except FileNotFoundError as err:
    st.error(
        "The trained model has not been found. Train it first by running "
        "`python -m churn.train --synthetic` (demo data) or `python -m churn.train` "
        "once the real dataset is in `data/raw/`."
    )
    st.code(str(err))
    st.stop()

model = bundle["model"]
explain_model = bundle["explain_model"]
saved_threshold = float(bundle["threshold"])
meta = bundle["metadata"]

# ------------------------------------------------------------- sidebar: economics
with st.sidebar:
    st.header("Economic assumptions")
    st.caption("Illustrative values in GBP. Adjust them to see how the recommendation changes.")
    defaults = BusinessAssumptions()
    offer_cost = st.slider("Cost of a retention offer (£)", 0.0, 200.0, float(defaults.offer_cost), 5.0)
    customer_value = st.slider("Value of keeping a customer (£)", 50.0, 2000.0, float(defaults.customer_value), 50.0)
    success_rate = st.slider("Chance the offer keeps a would-be churner", 0.0, 1.0, float(defaults.success_rate), 0.01,
                             format="%.2f")
    a = BusinessAssumptions(offer_cost=offer_cost, customer_value=customer_value, success_rate=success_rate)
    saved_assumptions = BusinessAssumptions(**bundle["assumptions"])
    # The saved threshold is only optimal for the assumptions it was chosen under. If the
    # sliders move, fall back to the break-even probability for the new economics.
    threshold = business.active_threshold(saved_threshold, saved_assumptions, a)
    st.divider()
    st.caption(
        f"Saved decision threshold: **{saved_threshold:.3f}** (chosen on validation data "
        f"under the default assumptions)."
    )
    if threshold != saved_threshold:
        st.caption(
            "Assumptions changed, so the app uses the break-even probability for the new "
            + ("costs: **no offer can pay back**." if threshold > 1 else f"costs: **{threshold:.3f}**.")
        )

# ------------------------------------------------------------- customer inputs
st.subheader("Customer details")
c1, c2, c3 = st.columns(3)
with c1:
    credit = st.number_input("Credit score", 300, 850, 650, 1)
    age = st.number_input("Age", 18, 100, 40, 1)
    tenure = st.number_input("Tenure (years with the bank)", 0, 10, 5, 1)
    balance = st.number_input("Account balance (£)", 0.0, 500_000.0, 100_000.0, 1_000.0)
with c2:
    products = st.selectbox("Number of products", [1, 2, 3, 4], index=0)
    geography = st.selectbox("Geography", list(config.VALID_CATEGORIES["Geography"]))
    gender = st.selectbox("Gender", list(config.VALID_CATEGORIES["Gender"]))
with c3:
    salary = st.number_input("Estimated salary (£)", 0.0, 500_000.0, 100_000.0, 1_000.0)
    has_card = st.radio("Has a credit card", ["Yes", "No"], horizontal=True) == "Yes"
    active = st.radio("Active member", ["Yes", "No"], horizontal=True) == "Yes"

inputs = sanitise({
    "CreditScore": credit, "Geography": geography, "Gender": gender, "Age": age,
    "Tenure": tenure, "Balance": balance, "NumOfProducts": products,
    "HasCrCard": int(has_card), "IsActiveMember": int(active), "EstimatedSalary": salary,
})
X = build_customer_frame(inputs)

# ------------------------------------------------------------- prediction and decision
try:
    p = float(models.predict_churn_proba(model, X)[0])
except Exception as err:  # keep the app alive and explain what went wrong
    st.error(f"Could not score this customer: {err}")
    st.stop()

ev = float(business.expected_value_per_customer(np.array([p]), a)[0])
offer = (p >= threshold) and (ev > 0)
band = risk_band(p)

st.subheader("Result")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Churn probability", f"{p:.1%}")
m2.metric("Risk band", band)
m3.metric("Expected value of an offer", gbp(ev), help="Probability x success rate x value saved, minus offer cost.")
m4.metric("Decision threshold", "none pays back" if threshold > 1 else f"{threshold:.3f}")

if offer:
    st.success(f"**Recommended action: Offer retention deal.** Expected value {gbp(ev)} per customer.")
else:
    reason = []
    if p < threshold:
        reason.append(f"churn probability is below the threshold of {min(threshold, 1.0):.2f}")
    if ev <= 0:
        reason.append("under your current assumptions an offer does not pay back")
    st.info("**Recommended action: No action.** " + "; ".join(reason).capitalize() + ".")

with st.expander("Why this recommendation?"):
    st.write(
        "The model estimates the chance this customer will leave. An offer is worth making only when "
        "the expected gain (chance of leaving x chance the offer works x value saved) exceeds its cost. "
        "The app recommends an offer only when both the probability clears the saved threshold and "
        "the expected value is positive under the current assumptions."
    )
    st.write(
        f"Break-even churn probability under current assumptions: "
        f"**{business.break_even_probability(a):.1%}**."
    )

# ------------------------------------------------------------- explanation
st.subheader("What drives this prediction")
try:
    contrib = explain.explain_customer(explain_model, X, top_k=6)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colours = ["tab:red" if v > 0 else "tab:green" for v in contrib["shap"]]
    ax.barh(contrib["feature"][::-1], contrib["shap"][::-1], color=colours[::-1])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Contribution to churn risk (log-odds; red raises risk, green lowers it)")
    ax.set_title("Top factors for this customer")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
except Exception as err:
    st.warning(f"Explanation unavailable: {err}")

st.caption(
    "These factors show what the model relies on for this prediction. They do not prove what "
    "causes a customer to leave."
)

# ------------------------------------------------------------- footer
st.divider()
st.caption(
    f"**Disclaimer:** portfolio demo. Model trained on {'synthetic demo data' if meta.get('is_synthetic') else 'public data'} "
    f"(source: {meta.get('data_source')}). Economic assumptions are illustrative, not measured. "
    "Not for real customer decisions. Churn means the customer had left the bank at the time of the data snapshot."
)
