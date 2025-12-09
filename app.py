import streamlit as st
import pandas as pd
from utils import load_pipeline, build_features, predict_proba, batch_predict
from ui import sidebar_inputs, threshold_control, show_about

st.set_page_config(page_title="Credit Risk (XGBoost Pipeline)", page_icon="💳", layout="centered")

st.title("Credit Risk Prediction — XGBoost Pipeline")
show_about()

pipe = load_pipeline("./models/credit_risk_pipeline.joblib")

st.header(" Single Prediction")
user_inputs = sidebar_inputs()

cols = st.columns(2)
with cols[0]:
    auto_calc = st.toggle("Auto-calc loan_percent_income from amount & income", value=True, help="If on, computes loan_percent_income = loan_amnt / person_income.")
with cols[1]:
    thr = threshold_control()

if st.button("Predict Default Risk", use_container_width=True):
    df_in = pd.DataFrame([user_inputs])
    df_in = build_features(df_in, auto_calc_lpi=auto_calc)
    proba = predict_proba(pipe, df_in)
    pred = int(proba >= thr)
    st.metric("Predicted Probability of Default", f"{proba:.3f}")
    st.success("Predicted Class: Default (1)") if pred == 1 else st.info("Predicted Class: Good (0)")

st.divider()
st.header(" Batch Scoring (CSV)")
up = st.file_uploader("Upload CSV with raw columns (no target needed).", type=["csv"])
if up is not None:
    df_csv = pd.read_csv(up)
    out = batch_predict(pipe, df_csv)
    st.write("Preview:", out.head())
    st.download_button("Download Predictions CSV", out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")
