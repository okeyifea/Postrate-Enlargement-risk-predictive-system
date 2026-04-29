# Prostate Enlargement Risk Predictor

This project is a browser-based predictive system with a Python backend API that estimates the risk of prostate enlargement from questionnaire responses.

## What it does

- Presents a step-by-step questionnaire in the browser
- Sends structured patient features to a Python prediction API
- Loads a persisted logistic regression model artifact from disk
- Predicts low, moderate, or high prostate enlargement risk
- Shows management strategies and escalation guidance
- Displays extracted features and model validation metrics returned by the API
- Stores prediction history in a local JSON Lines file
- Generates evaluation reports during training

## Approach

- Frontend: questionnaire UI in [index.html](./index.html) and [app.js](./app.js)
- Backend: Python HTTP API in [server.py](./server.py)
- Model artifact: [model.json](./model.json)
- Training pipeline: [train_model.py](./train_model.py)
- Sample dataset template: [data/sample_dataset.csv](./data/sample_dataset.csv)
- Prediction log: [data/prediction_records.jsonl](./data/prediction_records.jsonl)
- Evaluation reports: [evaluation_report.json](./evaluation_report.json) and [evaluation_report.md](./evaluation_report.md)
- ML algorithm: training pipeline compares logistic regression and random forest, then saves the best model
- Features: age, PSA level, IPSS score, BMI, nocturia, urinary frequency, weak stream, family history, diabetes

This is a more complete end-to-end ML application architecture, but it is still not clinically validated because it is not trained on a real medical dataset.

## Run

1. Start the backend:
   `python server.py`
2. Open `http://127.0.0.1:8000`

## Retrain the model

Run:

`python train_model.py`

If `data/real_dataset.csv` exists with the required columns, the trainer will use it. Otherwise it falls back to synthetic data. The trainer runs stratified cross-validation, compares logistic regression against random forest, and writes the best-performing model to [model.json](./model.json). Use [data/sample_dataset.csv](./data/sample_dataset.csv) as the schema template.

## Prediction history

Each API prediction is appended to [data/prediction_records.jsonl](./data/prediction_records.jsonl). Recent records are also available from:

`GET /api/records`

## Safety note

This is educational decision support only. It should not replace clinician evaluation, especially for urinary retention, blood in urine, fever, or severe pain.
