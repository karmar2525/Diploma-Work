import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import importlib.util
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import out_dir, random_seed, esm_model_name, embed_batch_size, mic_active_ugml
from evaluation import run_classification_task
from utils import (FEATURE_SETS, add_composition, load_embeddings, make_aligner,
                   sequence_identity)

# separate fungal activity experiment with two classification tasks
# compare peptide similarity and ESM-2 models (35M vs 650M)
# run: python 24_fungal_experiments.py
# skip the larger model: python 24_fungal_experiments.py --skip-big

BIG_MODEL = "facebook/esm2_t33_650M_UR50D"
BIG_BATCH = 8
TASKS = [("C. albicans", "Antifungal_Calbicans"), ("any fungus", "Active_fungal")]
SIMILAR = 0.4           # identity threshold for similar peptides
SCORE_CUTOFF = 0.8      # prefilter used in 20_regroup_positives.py

def load_module(path):
    # load a module whose filename starts with a number
    spec = importlib.util.spec_from_file_location("embed14", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def make_classifiers():
    # settings from 17_modules.py
    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "random forest": lambda: RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=random_seed),
    }

def describe(name, df, label_col, test_df):
    y = df[label_col].astype(int)
    groups = df["group_id"].value_counts()
    print(f"\n {name} ({label_col})")
    print(f"dev: {len(df)} peptides, {int(y.sum())} active and {int((1 - y).sum())} inactive; "
          f"test: {len(test_df)} peptides, {int(test_df[label_col].astype(int).sum())} active")
    print(f"groups of similar peptides in dev: {len(groups)}, the largest has {groups.iloc[0]} peptides, "
          f"{int((groups[groups > 1]).sum())} peptides ({(groups[groups > 1]).sum() / len(df) * 100:.0f}%) "
          f"are in a group with others")

def label_agreement(df, label_col):
    # compare labels of similar peptides from different groups
    aligner = make_aligner()
    seqs = df["sequence"].tolist()
    y = df[label_col].astype(int).values
    groups = df["group_id"].values
    same = total = 0
    start = time.time()
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            if groups[i] == groups[j]:
                continue
            short, long_ = sorted((len(seqs[i]), len(seqs[j])))
            if short < SIMILAR * long_:
                continue
            if aligner.score(seqs[i], seqs[j]) / long_ < SCORE_CUTOFF:
                continue
            if sequence_identity(aligner, seqs[i], seqs[j]) >= SIMILAR:
                total += 1
                same += int(y[i] == y[j])
    p = y.mean()
    chance = p * p + (1 - p) * (1 - p)
    print(f"pairs of different groups with identity >= {SIMILAR:.0%}: {total} "
          f"({time.time() - start:.0f} s), the same label in {same / max(total, 1) * 100:.0f}% of them, "
          f"by chance it would be {chance * 100:.0f}%")

def big_embeddings(rows, skip):
    # calculate and cache embeddings from the larger model
    if skip:
        return None
    tag = BIG_MODEL.split("/")[-1]
    path = out_dir / f"embeddings_fungal_{tag}.npz"
    if not path.exists():
        here = os.path.dirname(os.path.abspath(__file__))
        embed14 = load_module(os.path.join(here, "14_embed_esm2.py"))
        print(f"\nembedding {len(rows)} peptides with {BIG_MODEL}")
        embed = embed14.make_esm_embedder(BIG_MODEL)
        vectors = embed14.embed_all(rows["sequence"].tolist(), embed, BIG_BATCH)
        np.savez_compressed(path, ids=np.array(rows["ID_Peptide"].tolist(), dtype=str), embeddings=vectors)
        print(f"saved: {path}")
    emb = load_embeddings(path).drop_duplicates("ID_Peptide")
    emb.columns = [c.replace("emb_", "big_") if c.startswith("emb_") else c for c in emb.columns]
    return emb

def main(argv=None):
    parser = argparse.ArgumentParser(description="fungal activity as a separate experiment")
    parser.add_argument("--skip-big", action="store_true", help="do not use the 650M model")
    args = parser.parse_args(argv)

    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)
    tag = esm_model_name.split("/")[-1]

    # load embeddings for all labeled peptides
    labeled = master[master[[col for _, col in TASKS]].notna().any(axis=1)]
    emb_small = load_embeddings(out_dir / f"embeddings_{tag}.npz").drop_duplicates("ID_Peptide")
    emb_big = big_embeddings(labeled, args.skip_big)

    data = master.merge(emb_small, on="ID_Peptide", how="left")
    big_cols = []
    if emb_big is not None:
        data = data.merge(emb_big, on="ID_Peptide", how="left")
        big_cols = [c for c in emb_big.columns if c.startswith("big_")]
    small_cols = [c for c in emb_small.columns if c.startswith("emb_")]

    feature_sets = {
        "length only": ["length"],
        "3 physchem": FEATURE_SETS["3 physchem"],
        "hand-made: composition + length + 3 physchem": FEATURE_SETS["composition + length + 3 physchem"],
        f"ESM-2 35M ({len(small_cols)} dimensions)": small_cols,
    }
    if big_cols:
        feature_sets[f"ESM-2 650M ({len(big_cols)} dimensions)"] = big_cols

    results = []
    for name, col in TASKS:
        dev = data[(data["split"] == "dev") & data[col].notna()]
        test = data[(data["split"] == "final_test") & data[col].notna()]
        describe(name, dev, col, test)
        label_agreement(dev, col)
        results.append(run_classification_task(
            f"fungal activity: {name} (MIC <= {mic_active_ugml:g})", dev, col, feature_sets,
            make_classifiers()).assign(task=name))

    path = out_dir / "fungal_experiment_results.csv"
    pd.concat(results, ignore_index=True).to_csv(path, index=False)
    print("\nauprc of a random model is the positive rate")
    print(f"saved: {path}")

if __name__ == "__main__":
    main()
