import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import out_dir, random_seed, esm_model_name
from evaluation import REGRESSION_TARGETS, run_classification_task, run_regression_target
from utils import add_composition, load_embeddings, FEATURE_SETS

# name of the model, used in the file names
TAG = esm_model_name.split("/")[-1]

# the same cross-validation as in 12 and 13, but with the ESM-2 embeddings as features
# the hand-made features are in the table too, so both can be compared with the same models


def make_classifiers():
    # fixed settings, nothing is tuned on the validation data
    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "random forest": lambda: RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed),
    }


def make_regressors():
    # ridge picks its strength by its own internal cross-validation on the training part
    return {
        "ridge": (lambda: make_pipeline(
            StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000, 10000])),
            "ridgecv__sample_weight"),
        # a third of the features per split, with all of them a forest on 320 numbers is slow
        "random forest": (lambda: RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, max_features=0.3, n_jobs=-1,
            random_state=random_seed),
            "sample_weight"),
    }


def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)

    # only the dev part, the frozen test set is not used here
    dev = master[master["split"] == "dev"]
    print(f"dev rows: {len(dev)}")

    # add the embeddings and check that every peptide has one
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

    # classification
    tasks = [
        ("AMP vs non-AMP", dev, "label"),
        ("toxic (amps with a Toxic label)", dev[dev["Toxic"].notna()], "Toxic"),
        ("active against C. albicans", dev[dev["Antifungal_Calbicans"].notna()],
         "Antifungal_Calbicans"),
    ]
    results = [run_classification_task(name, df, label, feature_sets, make_classifiers())
               for name, df, label in tasks]
    pd.concat(results, ignore_index=True).to_csv(
        out_dir / f"embedding_classification_results_{TAG}.csv", index=False)
    print("\nauprc of a random model is the positive rate")

    # regression
    rows = []
    for target_name, (y_col, heads) in REGRESSION_TARGETS.items():
        df = dev[dev[y_col].notna()].copy()
        rows.extend(run_regression_target(target_name, y_col, df, heads,
                                          feature_sets, make_regressors()))
    pd.DataFrame(rows).to_csv(out_dir / f"embedding_regression_results_{TAG}.csv", index=False)

    print("\nrmse_mean_model is the error of always predicting the mean of the training labels")
    print(f"saved: {out_dir / f'embedding_classification_results_{TAG}.csv'}")
    print(f"saved: {out_dir / f'embedding_regression_results_{TAG}.csv'}")


if __name__ == "__main__":
    main()