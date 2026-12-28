import os
from pathlib import Path

import streamlit as st

DEFAULT_LOCAL_URL = "http://127.0.0.1:8000"

def _get_secret(name: str) -> str | None:
    try:
        return st.secrets[name]
    except Exception:
        return None

API_BASE_URL = (
    _get_secret("API_BASE_URL")
    or os.getenv("API_BASE_URL")
    or DEFAULT_LOCAL_URL
).rstrip("/")

API_PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"
API_HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
