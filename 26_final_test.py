import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import out_dir, random_seed, esm_model_name
from utils import FEATURE_SETS, add_composition, load_embeddings

# final evaluation on the frozen test set, run once
# train on all dev rows with fixed settings, then score the matching test rows

# 95% intervals use bootstrap samples of whole groups
# model differences use the same bootstrap samples

# run rehearsal: python 26_final_test.py
# run final evaluation once: python 26_final_test.py --final
# models are fixed before opening the test set
# main model: ESM-2 35M with logistic regression or ridge

TAG = esm_model_name.split("/")[-1]
DONE_FILE = out_dir / "final_test_done.txt"

# model name, feature set and algorithm; first is the main model
CLASSIFICATION_MODELS = [
    ("ESM-2 + logistic regression", "esm", "logistic"),
    ("hand-made + random forest", "hand", "forest"),
    ("3 physchem + logistic regression", "phys3", "logistic"),
    ("length only + logistic regression", "length", "logistic"),
]
REGRESSION_MODELS = [
    ("ESM-2 + ridge", "esm", "ridge"),
    ("hand-made + ridge", "hand", "ridge"),
]

# classification tasks: name, optional dataset filter and label column
CLASSIFICATION_TASKS = [
    ("module 1: AMP vs non-AMP, negatives of the same lengths", "amp_set_1to1", "label"),
    ("module 1: AMP vs non-AMP, harder negatives", "amp_set_matched", "label"),
    ("strong vs weak AMP", None, "Strong_AMP"),
    ("active against Gram-positive bacteria", None, "Active_Gram_pos"),
    ("active against Gram-negative bacteria", None, "Active_Gram_neg"),
    ("active against fungi", None, "Active_fungal"),
    ("active against C. albicans", None, "Antifungal_Calbicans"),
    ("toxic on human erythrocytes (HC50 < 100 ug/ml)", None, "Toxic_human"),
]
# regression tasks: name, target, optional weight and censoring columns
REGRESSION_TASKS = [
    ("HC50 on human erythrocytes", "HC50_human_log10", "HC50_human_weight", "HC50_human_any_censored"),
    ("best MIC of the AMPs", "MIC_best_log10", None, None),
]

def make_classifier(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed)

def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000, 10000]))

def load_data(final):
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    if not final:
        # rehearsal excludes test rows
        master = master[master["split"] == "dev"].reset_index(drop=True)
    master = add_composition(master)

    emb = load_embeddings(out_dir / f"embeddings_{TAG}.npz").drop_duplicates("ID_Peptide")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    data = master.merge(emb, on="ID_Peptide", how="left")
    if len(data) != len(master) or data[emb_cols].isna().any().any():
        sys.exit("some peptides have no embedding, run 14_embed_esm2.py again")

    feature_sets = {
        "esm": emb_cols,
        "hand": FEATURE_SETS["composition + length + 3 physchem"],
        "phys3": FEATURE_SETS["3 physchem"],
        "length": ["length"],
    }
    return data, feature_sets

def split_task(data, final, rows_filter, label):
    # split task data into training and scoring rows
    task = data if rows_filter is None else data[data[rows_filter] == 1]
    task = task[task[label].notna()]
    dev = task[task["split"] == "dev"]
    if final:
        return dev, task[task["split"] == "final_test"]
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(dev)), dev[label].values, dev["group_id"].values))
    train, val = folds[-1]
    return dev.iloc[train], dev.iloc[val]


def clf_metrics(y, score):
    if len(np.unique(y)) < 2:
        return {"auroc": np.nan, "auprc": np.nan}
    return {"auroc": roc_auc_score(y, score), "auprc": average_precision_score(y, score)}


def reg_metrics(y, pred, train_mean):
    r2 = 1.0 - ((y - pred) ** 2).sum() / ((y - train_mean) ** 2).sum()
    return {"r2": r2, "spearman": spearmanr(y, pred)[0]}


def bootstrap(groups, predictions, metric, n_boot, seed):
    # resample whole groups; use the same draws for every model
    # predictions map model names to arrays; metric returns scores for selected indices
    rng = np.random.RandomState(seed)
    members = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    names = list(members)
    draws = []
    for _ in range(n_boot):
        chosen = rng.choice(len(names), size=len(names), replace=True)
        index = np.concatenate([members[names[i]] for i in chosen])
        draws.append({model: metric(index, values) for model, values in predictions.items()})
    return draws


def summarize(task, model, estimate, draws, extra):
    rows = []
    for metric_name, value in estimate.items():
        values = np.array([d[model][metric_name] for d in draws], dtype=float)
        values = values[~np.isnan(values)]
        low, high = (np.percentile(values, 2.5), np.percentile(values, 97.5)) if len(values) else (np.nan, np.nan)
        rows.append({"task": task, "model": model, "metric": metric_name, "estimate": value,
                     "ci_low": low, "ci_high": high, **extra})
    return rows


def deltas(task, estimates, draws, primary):
    rows = []
    for model in estimates:
        if model == primary:
            continue
        for metric_name in estimates[primary]:
            diff = np.array([d[primary][metric_name] - d[model][metric_name] for d in draws], dtype=float)
            diff = diff[~np.isnan(diff)]
            if len(diff):
                rows.append({"task": task, "metric": metric_name, "main model": primary, "comparator": model,
                             "difference": estimates[primary][metric_name] - estimates[model][metric_name],
                             "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="final evaluation on the frozen test set")
    parser.add_argument("--final", action="store_true", help="the real evaluation on the test set (once)")
    parser.add_argument("--again", action="store_true", help="allow a second real evaluation (do not use it)")
    parser.add_argument("--bootstrap", type=int, default=2000, help="number of draws for the intervals")
    args = parser.parse_args(argv)

    if args.final:
        if DONE_FILE.exists() and not args.again:
            sys.exit(f"the test set was already used ({DONE_FILE.read_text().splitlines()[0]}). "
                     f"It is meant to be used once, nothing was done.")
        print("the frozen test set is read now, this is meant to be done once")
    else:
        print("rehearsal: the test set is NOT read, the last fold of dev is scored instead")
    suffix = "" if args.final else "_rehearsal"

    data, feature_sets = load_data(args.final)
    results, delta_rows, prediction_rows = [], [], []

    # classification
    for name, rows_filter, label in CLASSIFICATION_TASKS:
        train, test = split_task(data, args.final, rows_filter, label)
        y_train, y_test = train[label].astype(int).values, test[label].astype(int).values
        scores = {}
        for model_name, features, kind in CLASSIFICATION_MODELS:
            model = make_classifier(kind).fit(train[feature_sets[features]].values, y_train)
            scores[model_name] = model.predict_proba(test[feature_sets[features]].values)[:, 1]

        primary = CLASSIFICATION_MODELS[0][0]
        estimates = {m: clf_metrics(y_test, s) for m, s in scores.items()}
        draws = bootstrap(test["group_id"].values, scores,
                          lambda idx, s: clf_metrics(y_test[idx], s[idx]), args.bootstrap, random_seed)
        extra = {"n_train": len(train), "n_test": len(test), "positive_rate_test": y_test.mean()}
        for model_name in scores:
            results += summarize(name, model_name, estimates[model_name], draws, extra)
        delta_rows += deltas(name, estimates, draws, primary)
        for model_name, s in scores.items():
            prediction_rows += [{"task": name, "model": model_name, "ID_Peptide": i, "y_true": t, "score": v}
                                for i, t, v in zip(test["ID_Peptide"], y_test, s)]
        print(f"{name}: train {len(train)}, test {len(test)}, {primary}: AUROC "
              f"{estimates[primary]['auroc']:.3f}")

    # regression
    for name, target, weight_col, censor_col in REGRESSION_TASKS:
        train, test = split_task(data, args.final, None, target)
        w = np.ones(len(train)) if weight_col is None else train[weight_col].fillna(1.0).values
        train_mean = np.average(train[target].values, weights=w)
        preds = {}
        for model_name, features, _ in REGRESSION_MODELS:
            model = make_ridge().fit(train[feature_sets[features]].values, train[target].values,
                                     ridgecv__sample_weight=w)
            preds[model_name] = model.predict(test[feature_sets[features]].values)

        y_test = test[target].values
        subsets = [("all peptides", np.ones(len(test), dtype=bool))]
        if censor_col is not None:
            subsets.append(("peptides without a bound", (test[censor_col] == 0).values))
        for subset_name, mask in subsets:
            task_name = f"{name}, {subset_name}"
            groups = test["group_id"].values
            keep = np.where(mask)[0]
            estimates = {m: reg_metrics(y_test[keep], p[keep], train_mean) for m, p in preds.items()}
            keep_index = {i: k for k, i in enumerate(keep)}   # subset positions

            def metric(idx, values, keep=keep, keep_index=keep_index):
                idx = np.array([i for i in idx if i in keep_index])
                return reg_metrics(y_test[idx], values[idx], train_mean) if len(idx) > 2 else \
                    {"r2": np.nan, "spearman": np.nan}

            draws = bootstrap(groups, preds, metric, args.bootstrap, random_seed)
            extra = {"n_train": len(train), "n_test": len(keep), "positive_rate_test": np.nan}
            for model_name in preds:
                results += summarize(task_name, model_name, estimates[model_name], draws, extra)
            delta_rows += deltas(task_name, estimates, draws, REGRESSION_MODELS[0][0])
            if subset_name == "all peptides":
                for model_name, p in preds.items():
                    prediction_rows += [{"task": name, "model": model_name, "ID_Peptide": i, "y_true": t,
                                         "score": v} for i, t, v in zip(test["ID_Peptide"], y_test, p)]
        main_model = REGRESSION_MODELS[0][0]
        print(f"{name}: train {len(train)}, test {len(test)}, {main_model}: R2 "
              f"{reg_metrics(y_test, preds[main_model], train_mean)['r2']:.3f}")

    table = pd.DataFrame(results)
    table.to_csv(out_dir / f"final_test_results_{TAG}{suffix}.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(out_dir / f"final_test_differences_{TAG}{suffix}.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(out_dir / f"final_test_predictions_{TAG}{suffix}.csv", index=False)

    main_rows = table[table["model"].isin([CLASSIFICATION_MODELS[0][0], REGRESSION_MODELS[0][0]])]
    print("\nmain models, estimate and 95% interval (bootstrap of groups):")
    print(main_rows[["task", "metric", "estimate", "ci_low", "ci_high", "n_test"]].round(3).to_string(index=False))
    print(f"\nsaved: final_test_results_{TAG}{suffix}.csv, final_test_differences_{TAG}{suffix}.csv "
          f"and final_test_predictions_{TAG}{suffix}.csv in {out_dir}")

    if args.final:
        DONE_FILE.write_text(f"final evaluation done on {time.strftime('%Y-%m-%d %H:%M')}\n"
                             f"model {esm_model_name}, bootstrap draws {args.bootstrap}, seed {random_seed}\n")
        print(f"the test set is used now, {DONE_FILE.name} was written")

if __name__ == "__main__":
    main()
