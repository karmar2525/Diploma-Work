import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib

import pandas as pd

from config import out_dir, esm_model_name
from evaluation import CLASSIFICATION_METRICS, cross_validate_classifier, cross_validate_regressor

final_test = importlib.import_module("26_final_test")

TAG = esm_model_name.split("/")[-1]


def classification(data, feature_sets):
    rows = []
    for task_name, rows_filter, label in final_test.CLASSIFICATION_TASKS:
        task = data if rows_filter is None else data[data[rows_filter] == 1]
        task = task[task[label].notna()].reset_index(drop=True)
        print(f"\n{task_name}: {len(task)} peptides, positive rate {task[label].astype(int).mean():.2f}")
        for model_name, features, kind in final_test.CLASSIFICATION_MODELS:
            res = cross_validate_classifier(task, feature_sets[features], label,
                                            lambda kind=kind: final_test.make_classifier(kind))
            row = {"task": task_name, "model": model_name}
            for name in CLASSIFICATION_METRICS:
                row[name] = round(res[name][0], 3)
                row[f"{name}_sd"] = round(res[name][1], 3)
            row["n"] = len(task)
            row["positive_rate"] = round(task[label].astype(int).mean(), 3)
            rows.append(row)
            print(f"  {model_name}: AUROC {row['auroc']:.3f} +- {row['auroc_sd']:.3f}, MCC {row['mcc']:.3f}")
    return pd.DataFrame(rows)


def regression(data, feature_sets):
    rows = []
    for task_name, target, weight_col, censor_col in final_test.REGRESSION_TASKS:
        task = data[data[target].notna()].reset_index(drop=True)
        weight = pd.Series(1.0, index=task.index) if weight_col is None else task[weight_col].fillna(1.0)
        censored = pd.Series(0, index=task.index) if censor_col is None else task[censor_col]
        print(f"\n{task_name}: {len(task)} peptides")
        for model_name, features, _ in final_test.REGRESSION_MODELS:
            res = cross_validate_regressor(task, feature_sets[features], target, weight, censored,
                                           final_test.make_ridge, "ridgecv__sample_weight")
            for scored_on, r in res.items():
                if censor_col is None and scored_on == "exact only":
                    continue
                rows.append({"task": task_name, "model": model_name, "scored on": scored_on, "n": r["n"],
                             "r2": round(r["r2"], 3), "r2_sd": round(r["r2_sd"], 3),
                             "spearman": round(r["spearman"], 3), "spearman_sd": round(r["spearman_sd"], 3)})
                print(f"  {model_name}, {scored_on}: R2 {rows[-1]['r2']:.3f}, Spearman {rows[-1]['spearman']:.3f}")
    return pd.DataFrame(rows)


def main():
    data, feature_sets = final_test.load_data(False)
    print(f"dev rows: {len(data)}")

    path = out_dir / f"compared_models_classification_{TAG}.csv"
    classification(data, feature_sets).to_csv(path, index=False)
    print(f"\nsaved: {path}")

    path = out_dir / f"compared_models_regression_{TAG}.csv"
    regression(data, feature_sets).to_csv(path, index=False)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
