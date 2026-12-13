# IEEE-CIS Fraud Detection

End-to-end fraud-detection capstone using the IEEE-CIS Fraud Detection dataset.


## Project overview

This project builds a transaction-level fraud-risk scoring system with:
- reproducible preprocessing,
- baseline and refined model comparison,
- probability calibration,
- threshold selection,
- a FastAPI inference service,
- and a Streamlit demo UI.


## Architecture

```text
Processed data + model artifacts
        |
        v
FastAPI inference service (Render)
        |
        v
Streamlit demo UI (Streamlit Community Cloud)
```


## Live demo

- Streamlit app: ```ADD_STREAMLIT_URL```
- FastAPI docs: ```ADD_RENDER_URL/docs```


## Repository structure

```text
.
├── api/
│   ├── main.py
│   └── requirements.txt
├── streamlit_app/
│   ├── app.py
│   ├── config.py
│   └── requirements.txt
├── deployment/
│   └── deployment_metadata.json
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling_baselines.ipynb
│   ├── 04_model_refinement.ipynb
│   ├── 05_deployment_packaging.ipynb
│   ├── 06_fastapi_development.ipynb
│   ├── 07_streamlit_development.ipynb
│   └── 08_cloud_deployment.ipynb
├── render.yaml
└── README.md

```

## Modeling summary

- Temporal train/validation/holdout split.
- Baseline comparison across linear, tree-based, boosting, XGBoost, and CatBoost models.
- Refinement of the top three model families.
- Isotonic probability calibration.
- Threshold selection for fraud-review trade-offs.
- Final model exported for API serving.

## Local development

1. Install API dependencies

```bash
pip install -r api/requirements.txt

2. Run FastAPI

```bash
uvicorn api.main:app --reload --port 8000

3. Run Streamlit

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py


## Deployment

### FastAPI on Render

- Create a new Web Service from the GitHub repository.
- Build command:  pip install -r api/requirements.txt 
- Start command:  uvicorn api.main:app --host 0.0.0.0 --port $PORT

### Streamlit on Streamlit Community Cloud

- Create a new app from the GitHub repository.
- Main file: ```streamlit_app/app.py```
- Add secret: ```API_BASE_URL = "https://your-render-api.onrender.com"```

## Notes

Model artifacts and processed data are excluded from Git by default. For a public demo, upload the required artifacts to the deployment environment or ise a small artifact-release strategy.

