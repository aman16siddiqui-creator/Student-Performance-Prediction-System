<div align="center">

# 🎓 Student Performance Prediction System

**An end-to-end machine learning application that predicts a student's final grade and pass/fail probability — from raw data to a deployed Streamlit app.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

### 🚀 [Live Demo](https://YOUR-APP-NAME.streamlit.app) &nbsp;·&nbsp; 📓 [Colab Notebook](Student_Performance_Prediction.ipynb)

</div>

> Built for the **Devixo Solutions AI/ML Internship — Task 04: End-to-End ML Application with Deployment**.

---

## 📌 Overview

Teachers often notice struggling students too late. This project uses academic, family and lifestyle data to:

- 📈 **Predict the final grade** (0–20) — *regression*
- ✅ **Predict pass / fail** (grade ≥ 10) with a probability — *classification*
- 💡 **Explain the result** with the key factors and personalised suggestions

The user fills a form, clicks **Predict Performance**, and instantly gets the prediction, risk level, a probability gauge, feature importance and recommendations.

## ✨ Features

| Page | What it does |
|---|---|
| 🎯 **Predict** | Tabbed input form → predicted grade, pass probability, performance band (A–F), risk level, grade-trajectory chart, top influencing factors, suggestions, CSV download |
| 📊 **Data Explorer** | Interactive distributions, relationships, correlation heatmap, data-quality / outlier report, raw data |
| 🏆 **Model Performance** | Before-vs-after tuning tables, metric charts, confusion matrices, ROC curves, predicted-vs-actual, feature importance, best hyper-parameters |
| ℹ️ **About** | Project, dataset and pipeline description |

**Bonus features implemented:** prediction probability · feature importance · data visualisation page · model performance page · multiple model selection (sidebar).

## 📂 Dataset

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) — **Mathematics** course, **395 students**, 33 attributes from two Portuguese secondary schools (Cortez & Silva, 2008).
File: [`data/student-mat.csv`](data/student-mat.csv)

Target: `G3` (final grade, 0–20). Pass = `G3 ≥ 10`.

## 🔧 Methodology

**1. Data processing** (all inside one scikit-learn `Pipeline`, so the saved model accepts raw input)
- Missing values → median / most-frequent imputation *(none found in this dataset)*
- Duplicates removed *(none found)*
- Outliers detected with the IQR rule; heavy-tailed `absences` capped at the upper fence
- Categorical variables → one-hot encoding · numeric features → standard scaling
- Feature engineering → `avg_prev_grade`, `grade_trend`, `parent_edu`, `alcohol_index`, `social_index`, `support_count`

**2. Model development** — 6 models per task, 80/20 split + 5-fold cross-validation

| Regression | Classification |
|---|---|
| Linear Regression, Ridge, Random Forest, Gradient Boosting, SVR, KNN | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVC, KNN |

**3. Hyper-parameter tuning** — `GridSearchCV` **and** `RandomizedSearchCV` for every model; the better search is kept. Best model is chosen by tuned cross-validated score (R² / F1), not by the test set.

**4. Model saving** — final pipelines stored with Joblib in [`models/`](models/).

## 📊 Results (hold-out test set, 79 students)

### Regression — predict final grade

| Model (tuned) | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 1.158 | 1.908 | 0.822 |
| **Gradient Boosting ⭐** | **1.201** | **1.997** | **0.806** |
| Ridge | 1.468 | 2.229 | 0.758 |
| SVR | 1.476 | 2.293 | 0.744 |
| Linear Regression | 1.617 | 2.338 | 0.734 |
| KNN | 2.017 | 2.876 | 0.597 |

### Classification — predict pass / fail

| Model (tuned) | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Logistic Regression ⭐** | **0.886** | **0.911** | **0.953** |
| Gradient Boosting | 0.886 | 0.911 | 0.946 |
| Random Forest | 0.873 | 0.900 | 0.961 |
| SVC | 0.873 | 0.900 | 0.948 |
| Decision Tree | 0.873 | 0.898 | 0.942 |
| KNN | 0.835 | 0.881 | 0.905 |

⭐ = selected by tuned cross-validated score. Full tables (incl. before/after tuning, precision, recall, MSE) are in [`reports/`](reports/) and on the app's **Model Performance** page.

> **Note:** with only 395 students, differences of 1–2 % between models on the test set are within noise. Tuning clearly improved cross-validated scores (e.g. SVR R² 0.68 → 0.84), but test-set changes are mixed.

## 🖼️ Screenshots

<!-- Add screenshots to a /screenshots folder and uncomment: -->
<!-- ![Predict](screenshots/predict.png) -->
<!-- ![Model Performance](screenshots/performance.png) -->

## 🚀 Run locally

```bash
git clone https://github.com/YOUR-USERNAME/student-performance-predictor.git
cd student-performance-predictor

pip install -r requirements.txt
streamlit run app.py
```

Trained models are included. To retrain from scratch (~5 min): `python train.py`

## ☁️ Deploy

1. Push this repo to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → select the repo, branch `main`, main file `app.py`.
3. Deploy. If the cloud's scikit-learn version can't load the saved models, the app retrains automatically on first launch.

## 🗂️ Project structure

```
├── app.py                                  # Streamlit app (4 pages)
├── train.py                                # Training, tuning, evaluation, saving
├── utils.py                                # Shared preprocessing pipeline
├── Student_Performance_Prediction.ipynb    # Colab notebook (full workflow)
├── requirements.txt
├── data/student-mat.csv                    # Dataset
├── models/                                 # Saved Joblib models + metadata.json
├── reports/                                # Result tables (CSV)
└── .streamlit/config.toml                  # Theme
```

## ⚠️ Limitations

- First- and second-period grades (G1, G2) are the strongest predictors; accuracy drops without them.
- Small dataset (395 students, two schools) — results may not generalise to other contexts.
- A decision-support tool, not a verdict on any student.

## 🛠️ Tech stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib / Seaborn · Plotly · Streamlit · Joblib · Git & GitHub

## 📄 License & credits

Dataset: P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008 (UCI Machine Learning Repository).

---
<div align="center">Made for the Devixo Solutions AI/ML Internship</div>
