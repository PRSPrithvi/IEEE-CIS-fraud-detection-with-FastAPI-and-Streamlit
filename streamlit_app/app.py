import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

DEPLOYMENT_METADATA_PATH = Path(__file__).resolve().parent.parent / "deployment" / "deployment_metadata.json"
HOLDOUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "holdout_processed.parquet"

from config import get_api_base_url

API_BASE_URL = get_api_base_url()
API_PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"
API_HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

TARGET_COL = "isFraud"
RANDOM_STATE = 42

st.set_page_config(
    page_title="IEEE-CIS Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("IEEE-CIS Fraud Detection")
st.caption("Transaction-level fraud-risk scoring demo backed by a FastAPI inference service.")


@st.cache_data
def load_metadata():
    with open(DEPLOYMENT_METADATA_PATH, "r") as f:
        return json.load(f)


@st.cache_data
def load_sample_transaction():
    holdout_df = pd.read_parquet(HOLDOUT_PATH)
    sample_transaction = holdout_df.sample(n=1, random_state=RANDOM_STATE)
    return sample_transaction.iloc[0]


def make_json_safe(value):
    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (np.floating, float)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    return value


deployment_metadata = load_metadata()
sample_transaction = load_sample_transaction()

feature_columns = deployment_metadata["feature_columns"]
selected_threshold = float(deployment_metadata["selected_threshold"])
model_name = deployment_metadata["final_model_name"]
model_family = deployment_metadata["final_model_family"]

sample_features = {
    feature: make_json_safe(value)
    for feature, value in sample_transaction[feature_columns].to_dict().items()
}

st.sidebar.header("Model information")
st.sidebar.metric("Model", model_name)
st.sidebar.metric("Family", model_family)
st.sidebar.metric("Decision threshold", f"{selected_threshold:.2f}")

st.subheader("Transaction details")

col1, col2, col3 = st.columns(3)

with col1:
    transaction_amount = st.number_input(
        "Transaction amount",
        min_value=0.0,
        value=float(sample_features.get("TransactionAmt") or 0.0),
        step=1.0
    )

with col2:
    product_cd = st.text_input(
        "Product code",
        value=str(sample_features.get("ProductCD") or "")
    )

with col3:
    card4 = st.text_input(
        "Card issuer",
        value=str(sample_features.get("card4") or "")
    )

col4, col5, col6 = st.columns(3)

with col4:
    card6 = st.text_input(
        "Card type",
        value=str(sample_features.get("card6") or "")
    )

with col5:
    email_domain = st.text_input(
        "Purchaser email domain",
        value=str(sample_features.get("P_emaildomain") or "")
    )

with col6:
    device_type = st.text_input(
        "Device type",
        value=str(sample_features.get("DeviceType") or "")
    )

user_inputs = {
    "TransactionAmt": transaction_amount,
    "ProductCD": product_cd,
    "card4": card4,
    "card6": card6,
    "P_emaildomain": email_domain,
    "DeviceType": device_type
}

payload_features = sample_features.copy()

for feature, value in user_inputs.items():
    if feature in payload_features:
        payload_features[feature] = make_json_safe(value)

request_payload = {
    "features": payload_features
}

if st.button("Score transaction", type="primary"):
    try:
        with st.spinner("Scoring transaction..."):
            response = requests.post(
                API_PREDICT_ENDPOINT,
                json=request_payload,
                timeout=30
            )
            response.raise_for_status()
            prediction = response.json()

        probability = prediction["fraud_probability_calibrated"]
        fraud_prediction = prediction["fraud_prediction"]
        risk_band = prediction["risk_band"]

        st.subheader("Prediction result")

        col_result_1, col_result_2, col_result_3 = st.columns(3)

        with col_result_1:
            st.metric(
                "Fraud probability",
                f"{probability:.2%}"
            )

        with col_result_2:
            st.metric(
                "Decision",
                "Fraud" if fraud_prediction == 1 else "Legitimate"
            )

        with col_result_3:
            st.metric(
                "Risk band",
                risk_band.replace("_", " ").title()
            )

        st.progress(min(probability, 1.0))

        st.info(
            f"The model flagged this transaction as {'high risk' if fraud_prediction == 1 else 'low risk'} "
            f"using a decision threshold of {selected_threshold:.2f}."
        )

        with st.expander("Raw API response"):
            st.json(prediction)

    except requests.exceptions.RequestException as error:
        st.error("Could not connect to the FastAPI service. Ensure it is running on port 8000.")
        st.exception(error)

st.divider()
st.caption(
    "This demonstration uses a representative sample transaction to complete the full model feature schema. "
    "User-entered fields override corresponding values before the API request is sent."
)
