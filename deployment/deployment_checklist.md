# Deployment Checklist

## GitHub
- [ ] Repository is public.
- [ ] `.gitignore` excludes data, artifacts, and secrets.
- [ ] README includes project overview, architecture, and run instructions.
- [ ] Notebooks are cleaned and saved with outputs.
- [ ] No API keys or secrets are committed.

## FastAPI on Render
- [ ] Web Service created from GitHub repository.
- [ ] Build command: `pip install -r api/requirements.txt`
- [ ] Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
- [ ] `/health` returns `200`.
- [ ] `/model-info` returns `200`.
- [ ] `/predict` returns `200` with a valid request payload.
- [ ] Model artifacts are available to the deployed service.

## Streamlit Community Cloud
- [ ] App created from GitHub repository.
- [ ] Main file: `streamlit_app/app.py`
- [ ] `API_BASE_URL` secret points to the Render API.
- [ ] App loads without errors.
- [ ] Prediction button returns a result.
- [ ] UI displays probability, decision, and risk band.

## Final
- [ ] Live Streamlit URL added to README.
- [ ] Live FastAPI docs URL added to README.
- [ ] Screenshots added to README.
- [ ] Repository pinned on GitHub profile.
