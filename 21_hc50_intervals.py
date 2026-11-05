import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from config import out_dir
from utils import make_aligner, sequence_identity

# human HC50 intervals and a leakage check for extra Hemolytik peptides
# exact values become points; censored values remain bounds
# extra peptides are excluded if >=60% identical to validation or test peptides
# run: python 21_hc50_intervals.py

SIMILAR = 0.6          # identity threshold for related peptides
SCORE_CUTOFF = 0.8     # prefilter from 20_regroup_positives.py
ABOVE = [">", "≥", ">="]    # lower bounds
BELOW = ["<", "≤", "<="]    # upper bounds

def load_module(path):
    # load a module whose filename starts with a digit
    spec = importlib.util.spec_from_file_location("labels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def human_intervals(hc):
    # one interval per peptide
    rows = []
    for seq, grp in hc.groupby("sequence"):
        values = np.log10(grp["hc50_ugml"].values)
        codes = grp["hc50_censor"].fillna("").astype(str).str.strip().values
        above, below = np.isin(codes, ABOVE), np.isin(codes, BELOW)
        exact = ~(above | below)

        if exact.any():
            low = high = float(np.median(values[exact]))
        else:
            low = float(values[above].max()) if above.any() else -np.inf
            high = float(values[below].min()) if below.any() else np.inf

        if low > high:
            kind = "contradiction"
        elif low == high:
            kind = "exact"
        elif np.isinf(high):
            kind = "lower bound"
        elif np.isinf(low):
            kind = "upper bound"
        else:
            kind = "interval"
        rows.append({"sequence": seq, "log_low": low, "log_high": high, "kind": kind,
                     "n_measurements": len(grp)})
    return pd.DataFrame(rows)

def similar_pairs(extra_seqs, our_seqs):
    # extra and existing peptides with identity >= SIMILAR
    aligner = make_aligner()
    pairs = []
    start = time.time()
    for i, a in enumerate(extra_seqs):
        for j, b in enumerate(our_seqs):
            short, long_ = sorted((len(a), len(b)))
            if short < SIMILAR * long_:
                continue    # length ratio sets the maximum possible identity
            if aligner.score(a, b) / long_ < SCORE_CUTOFF:
                continue
            identity = sequence_identity(aligner, a, b)
            if identity >= SIMILAR:
                pairs.append((i, j, identity))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(extra_seqs)} extra peptides, {len(pairs)} similar pairs, "
                  f"{time.time() - start:.0f} s")
    return pairs

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    labels = load_module(os.path.join(here, "09_build_labels.py"))

    # human erythrocyte measurements
    hc, _, _ = labels.load_hc50_raw()
    hc = hc[hc.hc50_ugml.notna() & (hc.hc50_ugml > 0)].copy()
    hc = hc[hc["target_cell"].apply(labels.is_human_cell)]
    table = human_intervals(hc)
    n_contradiction = int((table["kind"] == "contradiction").sum())
    table = table[table["kind"] != "contradiction"].reset_index(drop=True)
    print(f"peptides with a measurement on human erythrocytes: {len(table) + n_contradiction}, "
          f"{n_contradiction} dropped because the bounds contradict each other")

    # peptides already in our dataset, with split and group
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    ours = master[master["HC50_human_log10"].notna()][["sequence", "split", "group_id"]].drop_duplicates("sequence")
    table = table.merge(ours, on="sequence", how="left")
    table["in_our_amps"] = table["split"].notna()

    print("\ntype of the interval:")
    print(pd.crosstab(table["kind"], table["in_our_amps"].map({True: "our AMPs", False: "extra (Hemolytik)"}))
          .to_string())

    # check which extra peptides are related to ours
    extra = table[~table["in_our_amps"]].reset_index(drop=True)
    ours_table = table[table["in_our_amps"]].reset_index(drop=True)
    print(f"\nthe identity of {len(extra)} extra peptides to {len(ours_table)} of our peptides")
    pairs = similar_pairs(extra["sequence"].tolist(), ours_table["sequence"].tolist())

    pair_table = pd.DataFrame(
        [(extra.loc[i, "sequence"], ours_table.loc[j, "sequence"], ours_table.loc[j, "split"], identity)
         for i, j, identity in pairs],
        columns=["extra_sequence", "our_sequence", "our_split", "identity"])
    pair_table.to_csv(out_dir / "hc50_extra_similar_pairs.csv", index=False)

    similar_any = set(pair_table["extra_sequence"])
    similar_test = set(pair_table[pair_table["our_split"] == "final_test"]["extra_sequence"])
    table["similar_to_ours"] = table["sequence"].isin(similar_any)
    table["similar_to_test"] = table["sequence"].isin(similar_test)
    table.to_csv(out_dir / "hc50_human_intervals.csv", index=False)

    print(f"\nextra peptides: {len(extra)}")
    print(f"  similar (>= {SIMILAR:.0%}) to at least one of our peptides: {len(similar_any)}")
    print(f"  similar to a peptide of the frozen test set (never usable): {len(similar_test)}")

    # extra peptides available for training in each fold
    # use the same rows and folds as in 17_modules.py
    dev = master[(master["split"] == "dev") & master["HC50_human_log10"].notna()].reset_index(drop=True)
    folds = GroupKFold(n_splits=5).split(np.zeros(len(dev)), dev["HC50_human_log10"].values,
                                         dev["group_id"].values)
    usable = []
    for number, (_, val) in enumerate(folds, start=1):
        val_seqs = set(dev.loc[val, "sequence"])
        related = set(pair_table[pair_table["our_sequence"].isin(val_seqs)]["extra_sequence"])
        blocked = related | similar_test
        usable.append(len(extra) - len(blocked))
        print(f"  fold {number}: {len(val)} validation peptides, {len(extra) - len(blocked)} extra peptides "
              f"can be used for training")
    print(f"\nsaved: hc50_human_intervals.csv and hc50_extra_similar_pairs.csv in {out_dir}")

if __name__ == "__main__":
    main()
