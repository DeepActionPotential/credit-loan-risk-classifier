import streamlit as st

HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN", "OTHER"]
LOAN_INTENT = ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
LOAN_GRADE = ["A", "B", "C", "D", "E", "F", "G"]
DEFAULT_FLAG = ["N", "Y"]

def show_about():
    st.caption(
        "End-to-end sklearn pipeline (preprocess + XGBoost). "
        "Outputs a probability of default and a class using a tunable threshold."
    )

def sidebar_inputs():
    st.subheader("Input Features")
    c1, c2 = st.columns(2)

    with c1:
        person_age = st.number_input("person_age", min_value=18, max_value=100, value=30)
        person_income = st.number_input("person_income", min_value=1000, max_value=1_000_000, value=60_000)
        person_emp_length = st.number_input("person_emp_length (years)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
        cb_hist_len = st.number_input("cb_person_cred_hist_length (years)", min_value=0, max_value=50, value=5)
        cb_default = st.selectbox("cb_person_default_on_file", DEFAULT_FLAG, index=0)

    with c2:
        loan_amnt = st.number_input("loan_amnt", min_value=500, max_value=100_000, value=10_000, step=500)
        loan_int_rate = st.number_input("loan_int_rate (%)", min_value=1.0, max_value=40.0, value=12.0, step=0.1)
        loan_percent_income = st.number_input("loan_percent_income", min_value=0.0, max_value=2.0, value=0.17, step=0.01)
        loan_grade = st.selectbox("loan_grade", LOAN_GRADE, index=2)
        loan_intent = st.selectbox("loan_intent", LOAN_INTENT, index=3)
        home_own = st.selectbox("person_home_ownership", HOME_OWNERSHIP, index=0)

    return {
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": home_own,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_default,
        "cb_person_cred_hist_length": cb_hist_len
    }

def threshold_control(default=0.50):
    return st.slider("Decision Threshold", 0.05, 0.95, value=float(default), step=0.01, help="Class = 1 if P(default) ≥ threshold.")
