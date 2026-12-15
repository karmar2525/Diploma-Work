import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import out_dir, esm_model_name
from evaluation import run_classification_task
from utils import add_composition, load_embeddings, FEATURE_SETS

TAG = esm_model_name.split("/")[-1]


def make_classifiers():
    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    }


def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)
    dev = master[master["split"] == "dev"]

    emb = load_embeddings(out_dir / f"embeddings_{TAG}.npz")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    dev = dev.merge(emb, on="ID_Peptide", how="left")
    if dev[emb_cols].isna().any().any():
        sys.exit("some peptides have no embedding, run 14_embed_esm2.py again")

    hand_made = FEATURE_SETS["composition + length + 3 physchem"]
    feature_sets = {
        "hand-made (24)": hand_made,
        "ESM-2 (480)": emb_cols,
        "ESM-2 + length + 3 physchem (484)": emb_cols + ["length", "charge_net", "gravy", "frac_KR"],
        "hybrid: ESM-2 + 24 hand-made (504)": emb_cols + hand_made,
    }
    print(f"hand-made features: {len(hand_made)}, embedding size: {len(emb_cols)}")

    tasks = [
        ("module 1, same-length negatives", dev[dev["amp_set_1to1"] == 1], "label"),
        ("module 1, harder negatives", dev[dev["amp_set_matched"] == 1], "label"),
        ("strong vs weak AMPs", dev[dev["Strong_AMP"].notna()], "Strong_AMP"),
        ("toxic on human erythrocytes", dev[dev["Toxic_human"].notna()], "Toxic_human"),
        ("active against fungi", dev[dev["Active_fungal"].notna()], "Active_fungal"),
    ]
    results = [run_classification_task(name, df, col, feature_sets, make_classifiers())
               for name, df, col in tasks]

    path = out_dir / f"hybrid_results_{TAG}.csv"
    pd.concat(results, ignore_index=True).to_csv(path, index=False)
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
