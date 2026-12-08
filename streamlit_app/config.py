import os

import streamlit as st

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    """
    Return the FastAPI base URL from Streamlit secrets, environment variables,
    or the local development default.
    """
    try:
        if "API_BASE_URL" in st.secrets:
            return st.secrets["API_BASE_URL"].rstrip("/")
    except Exception:
        pass

    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")
