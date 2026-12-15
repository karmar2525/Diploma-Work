import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (out_dir, random_seed, esm_model_name, hc50_trim, amp_neg_ratios,
                    mic_active_ugml, toxic_hc50_ugml)
from evaluation import run_classification_task, run_regression_target
from utils import add_composition, load_embeddings, FEATURE_SETS

TAG = esm_model_name.split("/")[-1]


TRIM_LEVELS = tuple(sorted({0.0, 0.01, hc50_trim}))

def make_classifiers():
    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "random forest": lambda: RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed),
    }

def make_regressors():
    return {
        "ridge": (lambda: make_pipeline(
            StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000, 10000])),
            "ridgecv__sample_weight"),
        "random forest": (lambda: RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, max_features=0.3, n_jobs=-1,
            random_state=random_seed),
            "sample_weight"),
    }

def run_hc50_module(dev, feature_sets):
    dev = dev.copy()
    dev["HC50_human_exact_weight"] = np.minimum(
        1.0, np.log1p(dev["HC50_human_exact_count"]) / np.log1p(20))
    dev["HC50_human_exact_any_censored"] = 0

    variants = [
        ("with bounds", "HC50_human_log10", ["HC50_human"]),
        ("exact values only", "HC50_human_exact_log10", ["HC50_human_exact"]),
    ]

    rows = []
    for variant, y_col, heads in variants:
        df = dev[dev[y_col].notna()].reset_index(drop=True)
        y = df[y_col]
        lo_core, hi_core = y.quantile(hc50_trim), y.quantile(1 - hc50_trim)
        eval_ok = ((y >= lo_core) & (y <= hi_core)).values
        print(f"\n##### HC50 human, {variant}: {len(df)} peptides, "
              f"scored on {int(eval_ok.sum())} (cut {hc50_trim * 100:g}% on both sides: "
              f"{10 ** lo_core:.1f} to {10 ** hi_core:.1f} ug/ml)")

        for trim in TRIM_LEVELS:
            lo, hi = y.quantile(trim), y.quantile(1 - trim)
            train_ok = ((y >= lo) & (y <= hi)).values
            name = f"HC50 human, {variant}, cut {trim * 100:g}%"
            result = run_regression_target(name, y_col, df, heads, feature_sets,
                                           make_regressors(),
                                           train_ok=train_ok, eval_ok=eval_ok)
            for row in result:
                row["variant"] = variant
                row["cut_per_side"] = trim
                row["n_train_pool"] = int(train_ok.sum())
            rows.extend(result)
    return rows

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)

    dev = master[master["split"] == "dev"]
    print(f"dev rows: {len(dev)}")

    emb = load_embeddings(out_dir / f"embeddings_{TAG}.npz")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    dev = dev.merge(emb, on="ID_Peptide", how="left")
    if dev[emb_cols].isna().any().any():
        sys.exit("some peptides have no embedding, run 14_embed_esm2.py again")
    print(f"embedding size: {len(emb_cols)}")

    hand_made = FEATURE_SETS["composition + length + 3 physchem"]
    extra = ["length", "charge_net", "gravy", "frac_KR"]
    feature_sets = {
        "hand-made: composition + length + 3 physchem": hand_made,
        "ESM-2 embedding": emb_cols,
        "ESM-2 embedding + length + 3 physchem": emb_cols + extra,
    }

    amp_sets = dict(feature_sets)
    amp_sets["length only"] = ["length"]

    results = []
    for r in amp_neg_ratios:
        df = dev[dev[f"amp_set_1to{r:g}"] == 1]
        results.append(run_classification_task(
            f"module 1: AMP (MIC <= {mic_active_ugml:g}) vs non-AMP, 1:{r:g}",
            df, "label", amp_sets, make_classifiers()))

    hard_sets = dict(amp_sets)
    hard_sets["3 physchem"] = FEATURE_SETS["3 physchem"]
    results.append(run_classification_task(
        f"module 1, harder negatives (matched by length, charge, GRAVY and K+R), 1:1",
        dev[dev["amp_set_matched"] == 1], "label", hard_sets, make_classifiers()))

    weak = dev[dev["Strong_AMP"].notna()]
    results.append(run_classification_task(
        f"strong (MIC <= {mic_active_ugml:g}) vs weak AMPs (MIC above it)",
        weak, "Strong_AMP", hard_sets, make_classifiers()))

    df = dev[dev["Antifungal_Calbicans"].notna()]
    results.append(run_classification_task(
        f"module 3: active against C. albicans (MIC <= {mic_active_ugml:g})",
        df, "Antifungal_Calbicans", feature_sets, make_classifiers()))

    for column, name in (("Active_Gram_pos", "Gram-positive"), ("Active_Gram_neg", "Gram-negative")):
        results.append(run_classification_task(
            f"module 3: active against {name} bacteria (MIC <= {mic_active_ugml:g})",
            dev[dev[column].notna()], column, hard_sets, make_classifiers()))

    results.append(run_classification_task(
        f"module 3: active against fungi (MIC <= {mic_active_ugml:g})",
        dev[dev["Active_fungal"].notna()], "Active_fungal", hard_sets, make_classifiers()))

    results.append(run_classification_task(
        f"HC50 on human erythrocytes as a classification: toxic (HC50 < {toxic_hc50_ugml:g} ug/ml)",
        dev[dev["Toxic_human"].notna()], "Toxic_human", hard_sets, make_classifiers()))

    path = out_dir / f"modules_classification_results_{TAG}.csv"
    pd.concat(results, ignore_index=True).to_csv(path, index=False)
    print("\nauprc of a random model is the positive rate")
    print(f"saved: {path}")

    mic_best = dev[dev["MIC_best_log10"].notna()].reset_index(drop=True)
    mic_best["MIC_best_weight"] = 1.0
    mic_best["MIC_best_any_censored"] = 0
    best_rows = run_regression_target("best MIC (log10 ug/ml) of the AMPs that have a MIC", "MIC_best_log10",
                                      mic_best, ["MIC_best"], feature_sets, make_regressors())
    pd.DataFrame(best_rows).to_csv(out_dir / f"modules_mic_best_results_{TAG}.csv", index=False)

    rows = run_hc50_module(dev, feature_sets)
    path = out_dir / f"modules_hc50_results_{TAG}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print("\nrmse_mean_model is the error of always predicting the mean of the training labels")
    print(f"saved: {path}")

if __name__ == "__main__":
    main()
