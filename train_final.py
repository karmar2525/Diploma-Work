import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amp_core import ESM_MODEL, hand_made_matrix

out_dir = Path(__file__).resolve().parent / "amp_preprocessing"
model_dir = out_dir / "final_model"
tag = ESM_MODEL.split("/")[-1]

MODULES = {
    "amp": (lambda d: d[d["amp_set_matched"] == 1], "label"),
    "toxic": (lambda d: d[d["Toxic_human"].notna()], "Toxic_human"),
    "antifungal": (lambda d: d[d["Active_fungal"].notna()], "Active_fungal"),
}

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    dev = master[master["split"] == "dev"]

    data = np.load(out_dir / f"embeddings_{tag}.npz", allow_pickle=True)
    emb = dict(zip([str(i) for i in data["ids"]], data["embeddings"]))

    model_dir.mkdir(exist_ok=True)
    for name, (select, label) in MODULES.items():
        df = select(dev).reset_index(drop=True)
        missing = [i for i in df["ID_Peptide"] if i not in emb]
        if missing:
            sys.exit(f"{len(missing)} peptides have no embedding, run 14_embed_esm2.py again")

        X = np.hstack([np.vstack([emb[i] for i in df["ID_Peptide"]]),
                       hand_made_matrix(df["sequence"].tolist())])
        y = df[label].astype(int).to_numpy()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        model.fit(X, y)

        path = model_dir / f"{name}_model.joblib"
        joblib.dump({"model": model, "n_features": X.shape[1], "esm_model": ESM_MODEL,
                     "n_train": len(y), "positive_rate": float(y.mean()), "label": label}, path)
        print(f"{name}: {len(y)} training sequences, {X.shape[1]} features, saved {path}")


if __name__ == "__main__":
    main()
