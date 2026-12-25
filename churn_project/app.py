from pathlib import Path
import json
import io

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction Dashboard")
st.caption("Machine-learning dashboard to identify customers who may be likely to leave.")

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_sample():
    return pd.read_csv(DATA_PATH)

def score_customers(df):
    artifact = load_artifact()
    X = df.drop(columns=["Churn", "customer_id"], errors="ignore")
    probabilities = artifact["pipeline"].predict_proba(X)[:, 1]
    result = df.copy()
    result["churn_probability"] = probabilities
    result["risk_tier"] = pd.cut(
        probabilities, [-1, 0.3, 0.6, 1.1], labels=["Low", "Medium", "High"]
    ).astype(str)
    result["predicted_churn"] = (probabilities >= artifact["threshold"]).astype(int)
    return result.sort_values("churn_probability", ascending=False)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train.py` from the project folder first.")
    st.stop()
if not DATA_PATH.exists():
    st.error("Dataset not found at data/churn.csv. Please check the project folder.")
    st.stop()

sample_df = load_sample()

st.sidebar.header("Dashboard options")
mode = st.sidebar.radio("Choose a task", ["Overview & batch prediction", "Predict one customer"])

if mode == "Overview & batch prediction":
    st.subheader("Customer overview and batch scoring")
    uploaded = st.file_uploader("Upload customer CSV (optional)", type=["csv"])
    try:
        customers = pd.read_csv(uploaded) if uploaded is not None else sample_df.copy()
        scored = score_customers(customers)
    except Exception as exc:
        st.error(f"Could not score this file: {exc}")
        st.info("Use the same input columns as data/churn.csv. The Churn and customer_id columns are optional.")
        st.stop()

    total = len(scored)
    high = int((scored["risk_tier"] == "High").sum())
    medium = int((scored["risk_tier"] == "Medium").sum())
    low = int((scored["risk_tier"] == "Low").sum())
    avg_risk = scored["churn_probability"].mean() * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{total:,}")
    c2.metric("High-risk customers", f"{high:,}")
    c3.metric("Medium-risk customers", f"{medium:,}")
    c4.metric("Average churn probability", f"{avg_risk:.1f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Customers by risk tier")
        risk_counts = scored["risk_tier"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        st.bar_chart(risk_counts)
    with right:
        st.markdown("#### Highest-risk customers")
        show_cols = [c for c in ["customer_id", "churn_probability", "risk_tier"] if c in scored.columns]
        st.dataframe(scored[show_cols].head(10), use_container_width=True, hide_index=True)

    st.markdown("#### All scored customers")
    st.dataframe(scored, use_container_width=True, hide_index=True)
    csv_bytes = scored.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download scored customers CSV", data=csv_bytes,
                       file_name="scored_customers.csv", mime="text/csv")

    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        with st.expander("Model evaluation metrics"):
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.json(metrics)
    image_path = ROOT / "reports" / "evaluation.png"
    if image_path.exists():
        with st.expander("Model evaluation charts"):
            st.image(str(image_path), use_container_width=True)

else:
    st.subheader("Predict churn risk for one customer")
    st.write("Enter customer details below. The trained model will estimate the churn probability.")
    features = sample_df.drop(columns=["Churn", "customer_id"], errors="ignore")
    values = {}
    with st.form("single_customer_form"):
        columns = st.columns(2)
        for index, column in enumerate(features.columns):
            series = features[column]
            with columns[index % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    default = float(series.median())
                    min_value = float(series.min())
                    max_value = float(series.max())
                    if min_value == max_value:
                        max_value = min_value + 1.0
                    if pd.api.types.is_integer_dtype(series):
                        values[column] = st.number_input(column.replace("_", " ").title(),
                            min_value=int(min_value), max_value=int(max_value), value=int(round(default)), step=1)
                    else:
                        values[column] = st.number_input(column.replace("_", " ").title(),
                            min_value=min_value, max_value=max_value, value=default, step=0.5, format="%.2f")
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    mode_value = str(series.mode(dropna=True).iloc[0]) if not series.mode(dropna=True).empty else options[0]
                    values[column] = st.selectbox(column.replace("_", " ").title(), options,
                        index=options.index(mode_value) if mode_value in options else 0)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        one_customer = pd.DataFrame([values], columns=features.columns)
        try:
            prediction = score_customers(one_customer).iloc[0]
            probability = float(prediction["churn_probability"])
            tier = str(prediction["risk_tier"])
            a, b = st.columns(2)
            a.metric("Churn probability", f"{probability:.1%}")
            b.metric("Risk category", tier)
            if tier == "High":
                st.warning("This customer is in the high-risk group. Consider reviewing their service experience.")
            elif tier == "Medium":
                st.info("This customer has medium churn risk. Monitor their engagement and feedback.")
            else:
                st.success("This customer is currently in the low-risk group.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("Note: This project uses synthetic demonstration data. Predictions are illustrative and should not be treated as guaranteed outcomes.")
