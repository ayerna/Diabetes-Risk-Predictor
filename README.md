# Diabetes Risk Predictor

A Streamlit app that predicts diabetes risk from health indicators and explains predictions with SHAP.

## Features
- Streamlit UI with light theme and helpful layout
- Logistic Regression model with StandardScaler
- SHAP explanations (waterfall + bar plots)

## Project structure
- `app.py` — Streamlit application
- `report_snippet.py` — Minimal code snippet for reports
- `.streamlit/config.toml` — Light theme configuration
- `diabetes_clean.csv` — Sample dataset (used for reference)
- `final dataset/` — Additional prepared datasets
- `diabetes_model.pkl`, `scaler.pkl` — Trained model and scaler
- `requirements.txt` — Python dependencies

## Quickstart

```pwsh
# Create and activate a virtual environment (Windows PowerShell)
python -m venv venv
./venv/Scripts/Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Notes
- Do not commit `venv/` or local caches; see `.gitignore`.
- Large private datasets or sensitive files should not be committed.

## SHAP compatibility
This app uses `shap.LinearExplainer` which is appropriate for scikit-learn `LogisticRegression`.
## Deployed at
https://diabetes-risk-predictor-ayerna.streamlit.app/
