import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (roc_auc_score, average_precision_score, mean_squared_error,
                             accuracy_score, f1_score, matthews_corrcoef)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import random_seed

REGRESSION_TARGETS = {
    "MIC Gram+": ("MIC_Gram_pos_log10", ["MIC_Gram_pos"]),
    "MIC Gram-": ("MIC_Gram_neg_log10", ["MIC_Gram_neg"]),
    "MIC fungal (all fungi)": ("MIC_fungal_log10", ["MIC_fungal"]),
    "MIC C. albicans": ("MIC_Calbicans_log10", ["MIC_Calbicans"]),
    "HC50": ("HC50_log10", ["HC50"]),
    "SI Gram+": ("SI_pos_log10", ["MIC_Gram_pos", "HC50"]),
    "SI Gram-": ("SI_neg_log10", ["MIC_Gram_neg", "HC50"]),
}


def make_classifiers():
    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "random forest": lambda: RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed),
    }


CLASSIFICATION_METRICS = ("auroc", "auprc", "mcc", "f1", "accuracy")


def cross_validate_folds(df, feature_cols, label_col, make_model, n_splits=5):
    X = df[feature_cols].values
    y = df[label_col].astype(int).values
    groups = df["group_id"].values

    folds = []
    for number, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups), start=1):
        if len(set(y[val_idx])) < 2:
            continue
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        p = model.predict_proba(X[val_idx])[:, 1]
        predicted = (p >= 0.5).astype(int)
        folds.append({"fold": number, "y": y[val_idx], "p": p, "n": len(val_idx),
                      "auroc": roc_auc_score(y[val_idx], p),
                      "auprc": average_precision_score(y[val_idx], p),
                      "mcc": matthews_corrcoef(y[val_idx], predicted),
                      "f1": f1_score(y[val_idx], predicted, zero_division=0),
                      "accuracy": accuracy_score(y[val_idx], predicted)})
    return folds


def cross_validate_classifier(df, feature_cols, label_col, make_model, n_splits=5):
    folds = cross_validate_folds(df, feature_cols, label_col, make_model, n_splits)
    if not folds:
        return {name: (np.nan, np.nan) for name in CLASSIFICATION_METRICS}
    return {name: (np.mean([f[name] for f in folds]), np.std([f[name] for f in folds]))
            for name in CLASSIFICATION_METRICS}


def run_classification_task(task_name, df, label_col, feature_sets, models):
    positive_rate = df[label_col].astype(int).mean()
    print(f"\n{task_name}")
    print(f"rows: {len(df)}, positive rate: {positive_rate:.2f}")

    rows = []
    for set_name, cols in feature_sets.items():
        for model_name, make_model in models.items():
            res = cross_validate_classifier(df, cols, label_col, make_model)
            row = {"task": task_name, "features": set_name, "model": model_name}
            for name in CLASSIFICATION_METRICS:
                row[name] = round(res[name][0], 3)
                row[f"{name}_sd"] = round(res[name][1], 3)
            row["n"] = len(df)
            row["positive_rate"] = round(positive_rate, 3)
            rows.append(row)

    result = pd.DataFrame(rows)
    print(result[["features", "model", "auroc", "auroc_sd", "auprc", "mcc", "mcc_sd", "f1", "accuracy"]]
          .to_string(index=False))
    return result


def make_regressors():
    return {
        "ridge": (lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                  "ridge__sample_weight"),
        "random forest": (lambda: RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed),
            "sample_weight"),
    }


def cross_validate_regressor(df, feature_cols, y_col, weight, censored, make_model,
                             weight_arg, n_splits=5, train_ok=None, eval_ok=None):

    X = df[feature_cols].values
    y = df[y_col].values
    w = weight.values
    c = censored.values
    groups = df["group_id"].values

    scores = {"all": [], "exact only": []}
    n_eval = {"all": 0, "exact only": 0}

    for train_idx, val_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        tr = train_idx if train_ok is None else train_idx[train_ok[train_idx]]
        model = make_model()
        model.fit(X[tr], y[tr], **{weight_arg: w[tr]})
        pred = model.predict(X[val_idx])
        train_mean = np.average(y[tr], weights=w[tr])

        base = np.ones(len(val_idx), dtype=bool) if eval_ok is None else eval_ok[val_idx]
        for name, mask in (("all", base),
                           ("exact only", base & (c[val_idx] == 0))):
            y_true = y[val_idx][mask]
            if mask.sum() < 5 or np.std(y_true) == 0:
                continue
            y_pred = pred[mask]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            rmse_mean = np.sqrt(np.mean((y_true - train_mean) ** 2))
            r2 = 1.0 - ((y_true - y_pred) ** 2).sum() / ((y_true - train_mean) ** 2).sum()
            scores[name].append((r2, rmse, rmse_mean, spearmanr(y_true, y_pred)[0]))
            n_eval[name] += int(mask.sum())

    result = {}
    for name, rows in scores.items():
        if not rows:
            result[name] = {k: np.nan for k in ("r2", "r2_sd", "rmse", "rmse_mean_model",
                                                "spearman", "spearman_sd")}
            result[name]["n"] = n_eval[name]
            continue
        arr = np.array(rows)
        result[name] = {
            "n": n_eval[name],
            "r2": arr[:, 0].mean(), "r2_sd": arr[:, 0].std(),
            "rmse": arr[:, 1].mean(), "rmse_mean_model": arr[:, 2].mean(),
            "spearman": arr[:, 3].mean(), "spearman_sd": arr[:, 3].std(),
        }
    return result


def run_regression_target(target_name, y_col, df, heads, feature_sets, models,
                          train_ok=None, eval_ok=None):
    weight = df[[f"{h}_weight" for h in heads]].min(axis=1)
    censored = df[[f"{h}_any_censored" for h in heads]].max(axis=1)

    print(f"\n{target_name} ({y_col})")
    print(f"labeled peptides: {len(df)}, with a censored measurement: {censored.mean():.0%}")

    rows = []
    for set_name, cols in feature_sets.items():
        for model_name, (make_model, weight_arg) in models.items():
            res = cross_validate_regressor(df, cols, y_col, weight, censored,
                                           make_model, weight_arg,
                                           train_ok=train_ok, eval_ok=eval_ok)
            for eval_name, r in res.items():
                rows.append({
                    "target": target_name,
                    "features": set_name,
                    "model": model_name,
                    "scored on": eval_name,
                    "n": r["n"],
                    "r2": round(r["r2"], 3),
                    "r2_sd": round(r["r2_sd"], 3),
                    "rmse": round(r["rmse"], 3),
                    "rmse_mean_model": round(r["rmse_mean_model"], 3),
                    "spearman": round(r["spearman"], 3),
                    "spearman_sd": round(r["spearman_sd"], 3),
                    "share_censored": round(censored.mean(), 3),
                })

    table = pd.DataFrame(rows)
    print(table[["features", "model", "scored on", "n", "r2", "r2_sd", "rmse",
                 "rmse_mean_model", "spearman"]].to_string(index=False))
    return rows
