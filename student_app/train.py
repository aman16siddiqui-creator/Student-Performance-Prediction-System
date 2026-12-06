"""Train, tune, compare and save the Student Performance models.

Run:  python train.py

Two tasks are solved on the UCI "Student Performance" (Mathematics) dataset:
  1. Regression      -> predict the final grade G3 (0-20)
  2. Classification  -> predict Pass (G3 >= 10) / Fail

For each task 6 models are trained, tuned (GridSearchCV + RandomizedSearchCV),
compared before/after tuning, and the best one is saved with Joblib.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from utils import (CATEGORICAL, ENGINEERED, INPUT_COLUMNS, MODEL_DIR, NUMERIC_RAW, PASS_MARK,
                   REPORT_DIR, TARGET, build_pipeline, clean, load_raw)

warnings.filterwarnings("ignore")
SEED = 42
N_ITER = 20  # RandomizedSearchCV iterations
M = "model__"


# --------------------------------------------------------------------------- #
# Model zoo: (estimator, GridSearchCV grid, RandomizedSearchCV distributions)
# --------------------------------------------------------------------------- #
def regression_models():
    return {
        "Linear Regression": (LinearRegression(),
                              {M + "fit_intercept": [True, False]}, None),
        "Ridge": (Ridge(random_state=SEED),
                  {M + "alpha": [0.01, 0.1, 1, 10, 50, 100]},
                  {M + "alpha": loguniform(1e-3, 1e3)}),
        "Random Forest": (RandomForestRegressor(random_state=SEED),
                          {M + "n_estimators": [100, 300], M + "max_depth": [None, 6, 10],
                           M + "min_samples_leaf": [1, 2, 4]},
                          {M + "n_estimators": randint(100, 500), M + "max_depth": [None, 4, 6, 8, 10, 14],
                           M + "min_samples_leaf": randint(1, 8), M + "max_features": ["sqrt", 0.5, 1.0]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                              {M + "n_estimators": [100, 200], M + "learning_rate": [0.03, 0.1],
                               M + "max_depth": [2, 3], M + "subsample": [0.8, 1.0]},
                              {M + "n_estimators": randint(80, 400), M + "learning_rate": loguniform(0.01, 0.3),
                               M + "max_depth": randint(2, 5), M + "subsample": uniform(0.6, 0.4)}),
        "SVR": (SVR(),
                {M + "C": [0.5, 1, 5, 10], M + "epsilon": [0.1, 0.5, 1], M + "gamma": ["scale", 0.01, 0.05]},
                {M + "C": loguniform(0.1, 50), M + "epsilon": uniform(0.05, 1.0),
                 M + "gamma": loguniform(1e-3, 1e-1)}),
        "KNN": (KNeighborsRegressor(),
                {M + "n_neighbors": [3, 5, 7, 9, 15], M + "weights": ["uniform", "distance"], M + "p": [1, 2]},
                {M + "n_neighbors": randint(3, 25), M + "weights": ["uniform", "distance"], M + "p": [1, 2]}),
    }


def classification_models():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                                {M + "C": [0.01, 0.1, 1, 10, 100]},
                                {M + "C": loguniform(1e-3, 1e3)}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {M + "max_depth": [2, 3, 5, 8, None], M + "min_samples_leaf": [1, 3, 5, 10]},
                          {M + "max_depth": [2, 3, 4, 5, 6, 8, None], M + "min_samples_leaf": randint(1, 15)}),
        "Random Forest": (RandomForestClassifier(random_state=SEED),
                          {M + "n_estimators": [100, 300], M + "max_depth": [None, 6, 10],
                           M + "min_samples_leaf": [1, 2, 4]},
                          {M + "n_estimators": randint(100, 500), M + "max_depth": [None, 4, 6, 8, 10, 14],
                           M + "min_samples_leaf": randint(1, 8), M + "max_features": ["sqrt", 0.5, 1.0]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                              {M + "n_estimators": [100, 200], M + "learning_rate": [0.03, 0.1],
                               M + "max_depth": [2, 3], M + "subsample": [0.8, 1.0]},
                              {M + "n_estimators": randint(80, 400), M + "learning_rate": loguniform(0.01, 0.3),
                               M + "max_depth": randint(2, 5), M + "subsample": uniform(0.6, 0.4)}),
        "SVC": (SVC(probability=True, random_state=SEED),
                {M + "C": [0.5, 1, 5, 10], M + "gamma": ["scale", 0.01, 0.05]},
                {M + "C": loguniform(0.1, 50), M + "gamma": loguniform(1e-3, 1e-1)}),
        "KNN": (KNeighborsClassifier(),
                {M + "n_neighbors": [3, 5, 7, 9, 15], M + "weights": ["uniform", "distance"], M + "p": [1, 2]},
                {M + "n_neighbors": randint(3, 25), M + "weights": ["uniform", "distance"], M + "p": [1, 2]}),
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def reg_metrics(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, 20)
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def cls_metrics(model, X, y_true):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_true, proba)}


def tune(pipe, grid, dist, scoring, cv, X, y):
    """Run GridSearchCV (+ RandomizedSearchCV if distributions given); return the better one."""
    gs = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=-1).fit(X, y)
    best, method = gs, "GridSearchCV"
    rs_score = None
    if dist is not None:
        rs = RandomizedSearchCV(pipe, dist, n_iter=N_ITER, scoring=scoring, cv=cv,
                                random_state=SEED, n_jobs=-1).fit(X, y)
        rs_score = float(rs.best_score_)
        if rs.best_score_ > gs.best_score_:
            best, method = rs, "RandomizedSearchCV"
    return best, method, float(gs.best_score_), rs_score


def clean_params(params):
    return {k.replace(M, ""): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def top_importance(model, X, y, scoring):
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=10,
                               random_state=SEED, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
    return {k: float(v) for k, v in imp.items()}


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    # ---------------- 1. DATA PROCESSING -------------------------------------
    raw = load_raw()
    df = clean(raw)
    df["Pass"] = (df[TARGET] >= PASS_MARK).astype(int)

    outliers = {}
    for c in NUMERIC_RAW:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers[c] = {"lower": float(lo), "upper": float(hi),
                       "count": int(((df[c] < lo) | (df[c] > hi)).sum())}
    preprocessing = {
        "rows_raw": int(len(raw)), "rows_clean": int(len(df)), "columns": int(raw.shape[1]),
        "missing_values": int(raw.isna().sum().sum()),
        "duplicates_removed": int(len(raw) - len(df)),
        "outliers": outliers, "capped_columns": ["absences"],
        "categorical_features": CATEGORICAL, "numeric_features": NUMERIC_RAW,
        "engineered_features": ENGINEERED,
        "pass_rate": float(df["Pass"].mean()), "pass_mark": PASS_MARK,
    }
    print(f"Data: {len(df)} rows | missing={preprocessing['missing_values']} | "
          f"duplicates removed={preprocessing['duplicates_removed']}")

    X = df[INPUT_COLUMNS]
    meta = {"preprocessing": preprocessing, "input_columns": INPUT_COLUMNS}

    # ---------------- 2/3. REGRESSION ----------------------------------------
    y = df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows, tuned, params = [], {}, {}
    for name, (est, grid, dist) in regression_models().items():
        pipe = build_pipeline(est)
        base = pipe.fit(Xtr, ytr)
        b_cv = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="r2").mean()
        rows.append({"Model": name, "Stage": "Baseline", **reg_metrics(yte, base.predict(Xte)),
                     "CV_Score": float(b_cv), "Method": "-"})
        search, method, g_cv, r_cv = tune(pipe, grid, dist, "r2", cv, Xtr, ytr)
        best = search.best_estimator_
        rows.append({"Model": name, "Stage": "Tuned", **reg_metrics(yte, best.predict(Xte)),
                     "CV_Score": float(search.best_score_), "Method": method})
        tuned[name], params[name] = best, {"method": method, "params": clean_params(search.best_params_),
                                           "grid_cv": g_cv, "random_cv": r_cv}
        print(f"[reg] {name:18s} base CV R2={b_cv:.3f} -> tuned CV R2={search.best_score_:.3f} ({method})")
    reg_df = pd.DataFrame(rows)
    t = reg_df[reg_df.Stage == "Tuned"].sort_values("CV_Score", ascending=False)
    reg_best = t.iloc[0]["Model"]
    pred = np.clip(tuned[reg_best].predict(Xte), 0, 20)
    meta["regression"] = {
        "results": reg_df.to_dict("records"), "best_model": reg_best, "best_params": params,
        "test_actual": yte.tolist(), "test_pred": [float(v) for v in pred],
        "importance": {n: top_importance(m, Xte, yte, "r2") for n, m in tuned.items()},
        "train_size": len(Xtr), "test_size": len(Xte),
    }
    reg_df.to_csv(REPORT_DIR / "regression_results.csv", index=False)
    joblib.dump({"models": tuned, "best": reg_best}, MODEL_DIR / "regression_models.joblib", compress=3)
    joblib.dump(tuned[reg_best], MODEL_DIR / "final_grade_model.joblib", compress=3)
    print(f"==> Best regression model: {reg_best}")

    # ---------------- 2/3. CLASSIFICATION ------------------------------------
    y = df["Pass"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, tuned, params, cms, rocs = [], {}, {}, {}, {}
    for name, (est, grid, dist) in classification_models().items():
        pipe = build_pipeline(est)
        base = pipe.fit(Xtr, ytr)
        b_cv = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1").mean()
        rows.append({"Model": name, "Stage": "Baseline", **cls_metrics(base, Xte, yte),
                     "CV_Score": float(b_cv), "Method": "-"})
        search, method, g_cv, r_cv = tune(pipe, grid, dist, "f1", cv, Xtr, ytr)
        best = search.best_estimator_
        rows.append({"Model": name, "Stage": "Tuned", **cls_metrics(best, Xte, yte),
                     "CV_Score": float(search.best_score_), "Method": method})
        tuned[name], params[name] = best, {"method": method, "params": clean_params(search.best_params_),
                                           "grid_cv": g_cv, "random_cv": r_cv}
        cms[name] = confusion_matrix(yte, best.predict(Xte)).tolist()
        fpr, tpr, _ = roc_curve(yte, best.predict_proba(Xte)[:, 1])
        rocs[name] = {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist()}
        print(f"[cls] {name:19s} base CV F1={b_cv:.3f} -> tuned CV F1={search.best_score_:.3f} ({method})")
    cls_df = pd.DataFrame(rows)
    t = cls_df[cls_df.Stage == "Tuned"].sort_values("CV_Score", ascending=False)
    cls_best = t.iloc[0]["Model"]
    meta["classification"] = {
        "results": cls_df.to_dict("records"), "best_model": cls_best, "best_params": params,
        "confusion_matrices": cms, "roc": rocs,
        "importance": {n: top_importance(m, Xte, yte, "f1") for n, m in tuned.items()},
        "train_size": len(Xtr), "test_size": len(Xte),
    }
    cls_df.to_csv(REPORT_DIR / "classification_results.csv", index=False)
    joblib.dump({"models": tuned, "best": cls_best}, MODEL_DIR / "classification_models.joblib", compress=3)
    joblib.dump(tuned[cls_best], MODEL_DIR / "final_pass_model.joblib", compress=3)
    print(f"==> Best classification model: {cls_best}")

    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(meta, f)
    print(f"Done in {time.time() - t0:.0f}s. Models saved in {MODEL_DIR}/")


if __name__ == "__main__":
    main()
