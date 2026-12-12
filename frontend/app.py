
import pandas as pd
import streamlit as st
import requests
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
)

API_URL='https://churn-e9ee.onrender.com/predict'

FEATURE_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]





st.title("🏦 Bank Customer Churn Predictor")
st.write("Estimate customer churn probability using an XGBoost classification pipeline.")


st.subheader("Customer Details")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input("Credit Score", 300, 900, 650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", 18, 100, 35)
        tenure = st.number_input("Tenure (Years)", 0, 10, 5)

    with col2:
        balance = st.number_input("Account Balance", 0.0, 500000.0, 75000.0, step=1000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_credit_card = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        is_active_member = st.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        estimated_salary = st.number_input("Estimated Salary", 0.0, 500000.0, 100000.0, step=1000.0)

    submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)
payload = {
    "Geography": geography,
    "Gender": gender,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": num_products,
    "HasCrCard": has_credit_card,
    "IsActiveMember": is_active_member,
    "EstimatedSalary": estimated_salary,
    "CreditScore": credit_score,
}
if submitted:
    try:
        response=requests.post(API_URL,json=payload)
        if response.status_code ==200:
          result=response.json()
          st.divider()
          st.subheader("Prediction Result")
          prediction = result["Churn"]

          if prediction == 1:
            st.error("Prediction: Customer is likely to **Churn** (1)")
          else:
            st.success("Prediction: Customer is likely to **Stay** (0)")
        else:
            st.error(f"API Error {response.status_code}: {response.text}")

        
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Academic machine-learning project. For demonstration purposes only.")
