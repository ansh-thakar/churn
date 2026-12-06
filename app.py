from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "bank_churn_model.joblib"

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


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact["model"], float(artifact.get("threshold", 0.5))
    return artifact, 0.5


st.title("🏦 Bank Customer Churn Predictor")
st.write("Estimate customer churn probability using an XGBoost classification pipeline.")

if not MODEL_PATH.exists():
    st.error(f"Model file `{MODEL_PATH.name}` not found in the app directory.")
    st.stop()

try:
    model, threshold = load_model(str(MODEL_PATH))
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

with st.sidebar:
    st.header("Model Details")
    st.write("**Algorithm:** XGBoost Classifier")
    st.write("**Pipeline:** OneHotEncoder + Classifier")
    st.write(f"**Threshold:** `{threshold:.2f}`")
    st.divider()
    st.caption("Predictions are model estimates, not guarantees.")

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

if submitted:
    input_df = pd.DataFrame(
        [[
            credit_score, geography, gender, age, tenure,
            balance, num_products, has_credit_card, is_active_member, estimated_salary
        ]],
        columns=FEATURE_COLUMNS,
    )

    try:
        prob = float(model.predict_proba(input_df)[0, 1])
        is_churn = prob >= threshold

        st.divider()
        st.subheader("Prediction Result")

        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{prob:.1%}")
        m2.metric("Decision", "Churn Likely" if is_churn else "Churn Less Likely")

        st.progress(prob)

        if is_churn:
            st.warning(f"Customer exceeds the {threshold:.2f} churn risk threshold.")
        else:
            st.success(f"Customer is below the {threshold:.2f} churn risk threshold.")

        with st.expander("Submitted Data"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Academic machine-learning project. For demonstration purposes only.")
