import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from config import out_dir, short_len_max, test_fraction, random_seed, amp_neg_ratios
from utils import match_negatives_by_length

out_dir.mkdir(parents=True, exist_ok=True)

# columns from the supervisor's table first, then the labels, then the rest
MAIN_COLS = [
    "ID_Peptide", "sequence", "length", "label", "group_id", "split",
    "charge_net", "gravy", "frac_KR",
    "MIC_Gram_pos_log10", "MIC_Gram_neg_log10", "MIC_fungal_log10", "HC50_log10",
    "SI_pos_log10", "SI_neg_log10",
    "MIC_Calbicans_log10", "Toxic", "Antifungal_Calbicans",
    "Strong_AMP", "HC50_human_log10", "HC50_human_exact_log10",
]

HEADS = ["MIC_Gram_pos", "MIC_Gram_neg", "MIC_fungal", "MIC_Calbicans", "HC50"]
TARGET_EXTRA_COLS = (
    [f"{h}_{s}" for h in HEADS for s in ("median", "count", "any_censored", "weight")]
    + ["HC50_human_only"]
    + [f"HC50_human_{s}" for s in ("median", "count", "any_censored", "weight")]
    + ["HC50_human_exact_count"]
)

# 1 = the row is in the amp module (strong amps and negatives matched to their lengths)
AMP_SET_COLS = [f"amp_set_1to{r:g}" for r in amp_neg_ratios]

OTHER_COLS = [
    "seq_id", "Cluster_ID_40", "Cluster_ID_50", "Cluster_ID_70", "Micro_Cluster",
    "N_Sources", "APD6_verified", "source_dbs",
    "Parent_UniProt_ID", "Window_Start", "Window_End",
    "Subcellular_Location", "Biological_Process",
]


def parse_clstr(clstr_path):
    # read the cd-hit .clstr file, every sequence id gets its cluster
    seq_to_cluster = {}
    current_cluster = None

    with open(clstr_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">Cluster"):
                current_cluster = line.replace(">", "").replace(" ", "_")
            elif line and current_cluster:
                parts = line.split(">")
                if len(parts) > 1:
                    seq_id = parts[1].split("...")[0].strip()
                    seq_to_cluster[seq_id] = current_cluster

    return seq_to_cluster


def physchem(seq):
    # net charge at pH 7, gravy and the fraction of K and R
    try:
        pa = ProteinAnalysis(seq)
        charge = pa.charge_at_pH(7.0)
        gravy = pa.gravy()
    except Exception:
        charge = gravy = np.nan
    frac_kr = (seq.count("K") + seq.count("R")) / len(seq)
    return charge, gravy, frac_kr


def positive_group(row):
    # amp with 11 aa or more: cd-hit cluster at 40%, amp with 10 aa or less: micro-cluster
    has_cd = isinstance(row["Cluster_ID_40"], str)
    has_micro = isinstance(row["Micro_Cluster"], str)
    if row["length"] > short_len_max and has_cd:
        return row["Cluster_ID_40"]
    if has_micro:
        return row["Micro_Cluster"]
    if has_cd:
        return row["Cluster_ID_40"]
    return f"singleton_{row['ID_Peptide']}"


def make_peptide_id(seq_id):
    return seq_id.replace(":", "_").replace("|", "_")


def assign_split(master):
    # split by group_id, separately for each class, so no cluster lands on both sides
    # a group that would go over the target by more than 20% stays in dev
    rng = random.Random(random_seed)
    master["split"] = "dev"

    for label in (1, 0):
        sub = master[master.label == label]
        sizes = sub.groupby("group_id").size()
        groups = sorted(sizes.index)
        rng.shuffle(groups)

        target = test_fraction * len(sub)
        test_groups = set()
        total = 0
        for g in groups:
            if total >= target:
                break
            if total + sizes[g] > target * 1.2:
                continue
            test_groups.add(g)
            total += sizes[g]

        mask = (master.label == label) & master.group_id.isin(test_groups)
        master.loc[mask, "split"] = "final_test"


def add_amp_sets(master):
    # amp module: strong amps (mic up to the limit) and negatives with the same length distribution
    # the other amps (no mic, or only a weak one) are in neither class
    # the negatives are matched inside every split, so dev and the test set both keep the ratio
    strong = (master.label == 1) & (master["Strong_AMP"] == 1)
    for r in amp_neg_ratios:
        col = f"amp_set_1to{r:g}"
        master[col] = 0
        master.loc[strong, col] = 1

    for split in ("dev", "final_test"):
        print(f"\nmatching negatives in {split}:")
        negatives = master[(master.label == 0) & (master.split == split)]
        pos_lengths = master.loc[strong & (master.split == split), "length"]
        chosen = match_negatives_by_length(negatives, pos_lengths, amp_neg_ratios, random_seed)
        for r in amp_neg_ratios:
            master.loc[chosen[r], f"amp_set_1to{r:g}"] = 1


def main():
    print("loading data...")
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    neg = pd.read_csv(out_dir / "negatives_filtered.csv")
    targets = pd.read_csv(out_dir / "targets_table.csv")

    # cluster ids from cd-hit for the positives
    print("parsing cd-hit clusters...")
    for thr in (40, 50, 70):
        clstr = parse_clstr(out_dir / f"positives_cdhit{thr}.fasta.clstr")
        pos[f"Cluster_ID_{thr}"] = pos["seq_id"].map(clstr)

    # positives
    pos_table = pos.merge(targets, on="sequence", how="left")
    pos_table["ID_Peptide"] = pos_table["seq_id"].apply(make_peptide_id)
    pos_table["group_id"] = pos_table.apply(positive_group, axis=1)

    # negatives, group_id is the protein they were cut from
    neg_table = neg.copy()
    neg_table["ID_Peptide"] = "nonAMP_" + neg_table["Parent_UniProt_ID"].astype(str)

    # if one protein gave more windows add the window position to the id
    dup = neg_table["ID_Peptide"].duplicated(keep=False)
    if dup.any():
        suffix = ("_" + neg_table["Window_Start"].astype(str)
                  + "_" + neg_table["Window_End"].astype(str))
        neg_table.loc[dup, "ID_Peptide"] = neg_table.loc[dup, "ID_Peptide"] + suffix[dup]
    neg_table["group_id"] = neg_table["Parent_UniProt_ID"].astype(str)

    master = pd.concat([pos_table, neg_table], ignore_index=True)

    # physicochemical features for both classes
    feats = master["sequence"].apply(physchem)
    master["charge_net"] = feats.apply(lambda t: t[0])
    master["gravy"] = feats.apply(lambda t: t[1])
    master["frac_KR"] = feats.apply(lambda t: t[2])

    assign_split(master)
    add_amp_sets(master)

    # unify the columns
    all_cols = MAIN_COLS + TARGET_EXTRA_COLS + AMP_SET_COLS + OTHER_COLS
    master = master.reindex(columns=all_cols)
    master.to_csv(out_dir / "master_table.csv", index=False)

    # control report
    print(f"\nmaster table saved: {len(master)} rows")
    print(f"positives: {(master.label == 1).sum()}")
    print(f"negatives: {(master.label == 0).sum()}")

    print("\n=== CONTROL REPORT ===")
    n_dup_id = int(master["ID_Peptide"].duplicated().sum())
    print(f"repeated ID_Peptide: {n_dup_id}")

    p = master[master.label == 1]
    n_long = int((p.length > short_len_max).sum())
    n_long_no_cluster = int(((p.length > short_len_max) & p.Cluster_ID_40.isna()).sum())
    n_short_no_micro = int(((p.length <= short_len_max) & p.Micro_Cluster.isna()).sum())
    print(f"amp >= 11 aa without a cd-hit cluster: {n_long_no_cluster} of {n_long}")
    print(f"amp <= 10 aa without a micro-cluster:  {n_short_no_micro}")
    print(f"unique group_id (AMP):     {p.group_id.nunique()}")
    print(f"unique group_id (non-AMP): {master[master.label == 0].group_id.nunique()}")

    print("\nsplit (rows):")
    print(master.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())

    # no group_id may be in both sets
    split_per_group = master.groupby("group_id")["split"].nunique()
    print(f"\ngroups in both sets: {int((split_per_group > 1).sum())}")

    print("\nregression labels by split:")
    reg_cols = ["MIC_Gram_pos_log10", "MIC_Gram_neg_log10", "MIC_fungal_log10",
                "MIC_Calbicans_log10", "HC50_log10", "SI_pos_log10", "SI_neg_log10"]
    print(master.groupby("split")[reg_cols].count().to_string())

    print("\nclassification labels by split (0 / 1):")
    for col in ["Toxic", "Antifungal_Calbicans"]:
        print(col)
        print(master.groupby("split")[col].value_counts().unstack(fill_value=0).to_string())

    print("\nstrong amps (Strong_AMP == 1) by split:")
    print(master[master.Strong_AMP == 1].groupby("split").size().to_string())

    print("\namp module, rows in the set by class and split:")
    for col in AMP_SET_COLS:
        sub = master[master[col] == 1]
        print(col)
        print(sub.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())
        print(f"median length: AMP {sub[sub.label == 1].length.median():g}, "
              f"non-AMP {sub[sub.label == 0].length.median():g}")

    print("\nhc50 module (human erythrocytes), labeled peptides by split:")
    print(master.groupby("split")[["HC50_human_log10", "HC50_human_exact_log10"]].count().to_string())

    print(f"\nsaved: {out_dir / 'master_table.csv'}")


if __name__ == "__main__":
    main()