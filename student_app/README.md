# 🎓 Student Performance Prediction System

End-to-end ML application (Devixo Solutions AI/ML Internship — Task 04).
Predicts a student's **final grade (0–20)** and **pass/fail probability** from academic, family and lifestyle data,
served through an interactive Streamlit app.

**Live demo:** https://9arzhd3bh9xnwr2adohtzv.streamlit.app/

## Dataset
UCI *Student Performance* (Mathematics) — 395 students, 33 attributes (Cortez & Silva, 2008).
File: `data/student-mat.csv`.

## What's inside
| Requirement | Where |
|---|---|
| Data processing (missing values, duplicates, outliers, encoding, scaling, feature engineering) | `utils.py`, `train.py` |
| 6 regression + 6 classification models, compared | `train.py` |
| Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC / MAE, MSE, RMSE, R² | `train.py`, `reports/*.csv` |
| GridSearchCV + RandomizedSearchCV, before/after comparison | `train.py`, Model Performance page |
| Model saving with Joblib | `models/` |
| Streamlit app (input form, predict button, result, details) | `app.py` |
| Bonus: probability, feature importance, data viz page, model performance page, multiple model selection | `app.py` |

## Run locally
```bash
pip install -r requirements.txt
python train.py          # optional: models are already included (~5 min)
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io -> **New app** -> pick the repo, branch `main`, main file `app.py`.
3. Deploy. If the saved models are incompatible with the cloud's scikit-learn version, the app retrains automatically on first launch.

## Structure
```
app.py     Streamlit app (4 pages)
train.py   Training, tuning, evaluation, saving
utils.py   Shared preprocessing pipeline
data/      Dataset
models/    Saved Joblib models + metadata.json
reports/   Result tables (CSV)
```
