"""Shared data-processing code for the Student Performance Prediction System.

Everything that touches raw data lives here so that training (train.py) and the
Streamlit app (app.py) use *exactly* the same logic. The saved model is a full
scikit-learn Pipeline, so it accepts raw user input and does outlier capping,
feature engineering, imputation, scaling and encoding by itself.
"""
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

PASS_MARK = 10  # final grade (0-20 scale) >= 10 counts as "Pass"
TARGET = "G3"

CATEGORICAL = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
]
NUMERIC_RAW = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2",
]
INPUT_COLUMNS = CATEGORICAL + NUMERIC_RAW
ENGINEERED = [
    "avg_prev_grade", "grade_trend", "parent_edu",
    "alcohol_index", "social_index", "support_count",
]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Load the UCI Student Performance (Mathematics) dataset."""
    return pd.read_csv(path, sep=";")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and strip whitespace in text columns."""
    df = df.copy()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()
    return df.drop_duplicates().reset_index(drop=True)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorise heavy-tailed columns using the IQR rule learned on training data."""

    def __init__(self, columns=("absences",), factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in self.columns:
            q1, q3 = X[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo = max(q1 - self.factor * iqr, X[c].min())
            hi = q3 + self.factor * iqr
            self.bounds_[c] = (float(lo), float(hi))
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create extra predictive features from the raw columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        yes = lambda c: (X[c] == "yes").astype(int)
        X["avg_prev_grade"] = (X["G1"] + X["G2"]) / 2          # overall earlier performance
        X["grade_trend"] = X["G2"] - X["G1"]                    # improving or declining?
        X["parent_edu"] = X["Medu"] + X["Fedu"]                 # combined parental education
        X["alcohol_index"] = (5 * X["Dalc"] + 2 * X["Walc"]) / 7  # weighted weekly alcohol use
        X["social_index"] = (X["goout"] + X["freetime"]) / 2    # social / free-time load
        X["support_count"] = yes("schoolsup") + yes("famsup") + yes("paid")  # support systems
        return X


def build_pipeline(estimator) -> Pipeline:
    """Full preprocessing + model pipeline that takes RAW input columns."""
    numeric = NUMERIC_RAW + ENGINEERED
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([
        ("cap", OutlierCapper()),
        ("fe", FeatureEngineer()),
        ("prep", prep),
        ("model", estimator),
    ])


def grade_band(grade: float) -> tuple[str, str]:
    """Return (letter, description) for a 0-20 grade."""
    if grade >= 16:
        return "A", "Excellent"
    if grade >= 14:
        return "B", "Very good"
    if grade >= 12:
        return "C", "Good"
    if grade >= PASS_MARK:
        return "D", "Satisfactory"
    return "F", "Fail"
