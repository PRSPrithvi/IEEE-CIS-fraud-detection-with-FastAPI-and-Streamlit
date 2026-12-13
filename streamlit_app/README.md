# IEEE-CIS Fraud Detection - Streamlit Demo

This directory contains a Streamlit interface for the IEEE-CIS fraud-detection API.

## Requirements

- FastAPI service running on port 8000
- Streamlit installed
- Deployment metadata available in the `deployment/` directory
- Processed holdout data available in the `data/processed/` directory

## Run locally

From the project root:

```bash
/opt/anaconda3/bin/python -m uvicorn api.main:app --reload --port 8000

In another terminal:

```bash
/opt/anaconda3/bin/python -m streamlit run streamplit_app/app.py

Then open:

```text
http://localhost:8501

## How it works:

The Streamlit app:

1. loads deployment metadata,
2. loads a representative sample transaction,
3. lets the user override selected fields,
4. sends a complete feature payload to the FastAPI ```/predict``` endpoint,
5. displays fraud probability, decision, and risk band.


## API connection

The app expects the FastAPI service at:

```text 
http://127.0.0.1:8000

If the API is not running, the app will display a connection error.
