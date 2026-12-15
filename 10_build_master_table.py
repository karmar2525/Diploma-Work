import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from config import (out_dir, short_len_max, test_fraction, random_seed, amp_neg_ratios,
                    group_identity, matched_negative_features)
from utils import all_pairs, match_negatives_by_length, match_negatives_by_properties

out_dir.mkdir(parents=True, exist_ok=True)

MAIN_COLS = [
    "ID_Peptide", "sequence", "length", "label", "group_id", "split",
    "charge_net", "gravy", "frac_KR",
    "MIC_Gram_pos_log10", "MIC_Gram_neg_log10", "MIC_fungal_log10", "HC50_log10",
    "SI_pos_log10", "SI_neg_log10",
    "MIC_Calbicans_log10", "Toxic", "Antifungal_Calbicans",
    "Strong_AMP", "HC50_human_log10", "HC50_human_exact_log10",
    "Active_Gram_pos", "Active_Gram_neg", "Toxic_human", "Active_fungal", "MIC_best_log10",
]

HEADS = ["MIC_Gram_pos", "MIC_Gram_neg", "MIC_fungal", "MIC_Calbicans", "HC50"]
TARGET_EXTRA_COLS = (
    [f"{h}_{s}" for h in HEADS for s in ("median", "count", "any_censored", "weight")]
    + ["HC50_human_only"]
    + [f"HC50_human_{s}" for s in ("median", "count", "any_censored", "weight")]
    + ["HC50_human_exact_count"]
)

AMP_SET_COLS = [f"amp_set_1to{r:g}" for r in amp_neg_ratios] + ["amp_set_matched"]

OTHER_COLS = [
    "seq_id", "Cluster_ID_40", "Cluster_ID_50", "Cluster_ID_70", "Micro_Cluster",
    "N_Sources", "APD6_verified", "source_dbs", "Identity_Group",
    "Parent_UniProt_ID", "Window_Start", "Window_End",
    "Subcellular_Location", "Biological_Process",
]


def parse_clstr(clstr_path):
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
    try:
        pa = ProteinAnalysis(seq)
        charge = pa.charge_at_pH(7.0)
        gravy = pa.gravy()
    except Exception:
        charge = gravy = np.nan
    frac_kr = (seq.count("K") + seq.count("R")) / len(seq)
    return charge, gravy, frac_kr


def positive_group(row):
    if isinstance(row["Identity_Group"], str):
        return row["Identity_Group"]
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


SPLIT_TRIES = 500


def ks_distance(a, b):
    top = int(max(a.max(), b.max())) + 1
    ca = np.cumsum(np.bincount(a, minlength=top)) / len(a)
    cb = np.cumsum(np.bincount(b, minlength=top)) / len(b)
    return float(np.abs(ca - cb).max())


def split_positives(pos):
    names = sorted(pos["group_id"].unique())
    codes = pos["group_id"].map({name: i for i, name in enumerate(names)}).values
    sizes = np.bincount(codes)
    lengths = pos["length"].values.astype(int)
    subsets = {
        "all AMPs": np.ones(len(pos), dtype=bool),
        "strong AMPs": (pos["Strong_AMP"] == 1).values,
        "human HC50": pos["HC50_human_log10"].notna().values,
        "Gram-positive": pos["Active_Gram_pos"].notna().values,
        "Gram-negative": pos["Active_Gram_neg"].notna().values,
        "fungal": pos["Active_fungal"].notna().values,
    }
    target = test_fraction * len(pos)

    def candidate(seed):
        order = np.random.RandomState(seed).permutation(len(names))
        is_test = np.zeros(len(names), dtype=bool)
        total = 0
        for g in order:
            if total >= target:
                break
            if total + sizes[g] > target * 1.2:
                continue
            is_test[g] = True
            total += sizes[g]
        return is_test

    def evaluate(is_test):
        row_test = is_test[codes]
        parts = {}
        for name, mask in subsets.items():
            in_test, in_dev = mask & row_test, mask & ~row_test
            distance = ks_distance(lengths[in_dev], lengths[in_test]) if in_test.any() and in_dev.any() else 1.0
            parts[name] = (distance, in_test.sum() / mask.sum())
        score = sum(d + abs(share - test_fraction) for d, share in parts.values())
        return score, parts

    first_score, first_parts = evaluate(candidate(0))
    best_seed, best_score, best_parts = 0, first_score, first_parts
    for seed in range(1, SPLIT_TRIES):
        score, parts = evaluate(candidate(seed))
        if score < best_score:
            best_seed, best_score, best_parts = seed, score, parts

    table = pd.DataFrame({
        "KS distance, a random order": {k: v[0] for k, v in first_parts.items()},
        "KS distance, chosen": {k: v[0] for k, v in best_parts.items()},
        "test share, a random order": {k: v[1] for k, v in first_parts.items()},
        "test share, chosen": {k: v[1] for k, v in best_parts.items()},
    })
    print(f"\nsplit of the positives: the best of {SPLIT_TRIES} random orders of the groups "
          f"(number {best_seed}), length of the test set against dev:")
    print(table.round(3).to_string())
    return candidate(best_seed)[codes]


def merge_groups_on_whole_table(master, workers):
    print("\ngroups of the whole table: identity of all pairs, the positives and the negatives together")
    master = master.reset_index(drop=True)
    edges = [e for e in all_pairs(master["sequence"].tolist(), workers) if e[2] >= group_identity]

    parent = {g: g for g in master["group_id"].unique()}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    groups = master["group_id"].values
    for i, j, _ in edges:
        a, b = find(groups[i]), find(groups[j])
        if a != b:
            parent[a] = b
    root = master["group_id"].map(find)

    is_positive_group = set(master.loc[master.label == 1, "group_id"])
    members = {}
    for g in parent:
        members.setdefault(find(g), []).append(g)
    name = {}
    for r, groups_of_root in members.items():
        positive_names = sorted(g for g in groups_of_root if g in is_positive_group)
        chosen = positive_names[0] if positive_names else sorted(groups_of_root)[0]
        name[r] = chosen
    new_group = root.map(name)

    joined = sum(1 for v in members.values() if len(v) > 1)
    print(f"pairs with an identity of at least {group_identity}: {len(edges)}")
    print(f"groups before: {len(parent)}, after: {len(members)}, joined groups: {joined}")

    with_amp = set(new_group[master.label == 1])
    drop = (master.label == 0) & new_group.isin(with_amp)
    print(f"negatives removed because they are in a group with an AMP: {int(drop.sum())}")
    master["group_id"] = new_group
    return master[~drop].reset_index(drop=True)


def assign_split(master):
    master["split"] = "dev"

    pos_index = master.index[master.label == 1]
    in_test = split_positives(master.loc[pos_index])
    master.loc[pos_index[in_test], "split"] = "final_test"

    rng = random.Random(random_seed)
    sub = master[master.label == 0]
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
    master.loc[(master.label == 0) & master.group_id.isin(test_groups), "split"] = "final_test"


def add_amp_sets(master):
    strong = (master.label == 1) & (master["Strong_AMP"] == 1)
    for r in amp_neg_ratios:
        col = f"amp_set_1to{r:g}"
        master[col] = 0
        master.loc[strong, col] = 1

    master["amp_set_matched"] = 0
    master.loc[strong, "amp_set_matched"] = 1

    for split in ("dev", "final_test"):
        print(f"\nmatching negatives in {split}:")
        negatives = master[(master.label == 0) & (master.split == split)]
        pos_lengths = master.loc[strong & (master.split == split), "length"]
        chosen = match_negatives_by_length(negatives, pos_lengths, amp_neg_ratios, random_seed)
        for r in amp_neg_ratios:
            master.loc[chosen[r], f"amp_set_1to{r:g}"] = 1

        positives = master[strong & (master.split == split)]
        matched, missing = match_negatives_by_properties(negatives, positives, matched_negative_features)
        master.loc[matched, "amp_set_matched"] = 1
        print(f"matched by {matched_negative_features}: {len(matched)} negatives for "
              f"{len(positives)} positives" + (f", {missing} without a partner" if missing else ""))


def main():
    print("loading data...")
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    neg = pd.read_csv(out_dir / "negatives_filtered.csv")
    targets = pd.read_csv(out_dir / "targets_table.csv")

    print("parsing cd-hit clusters...")
    for thr in (40, 50, 70):
        clstr = parse_clstr(out_dir / f"positives_cdhit{thr}.fasta.clstr")
        pos[f"Cluster_ID_{thr}"] = pos["seq_id"].map(clstr)

    groups_path = out_dir / "positive_groups.csv"
    pos["Identity_Group"] = np.nan
    if groups_path.exists():
        column = f"group_{round(group_identity * 100)}"
        groups = pd.read_csv(groups_path)
        if column not in groups.columns:
            sys.exit(f"there is no column {column} in positive_groups.csv, "
                     f"group_identity in config.py must be 0.4, 0.5 or 0.6")
        pos["Identity_Group"] = pos["seq_id"].map(dict(zip(groups["seq_id"], groups[column])))
        print(f"groups of the positives: identity graph, threshold {group_identity}")
    else:
        print("groups of the positives: cd-hit clusters (run 20_regroup_positives.py for the identity groups)")

    pos_table = pos.merge(targets, on="sequence", how="left")
    pos_table["ID_Peptide"] = pos_table["seq_id"].apply(make_peptide_id)
    pos_table["group_id"] = pos_table.apply(positive_group, axis=1)

    neg_table = neg.copy()
    neg_table["ID_Peptide"] = "nonAMP_" + neg_table["Parent_UniProt_ID"].astype(str)

    dup = neg_table["ID_Peptide"].duplicated(keep=False)
    if dup.any():
        suffix = ("_" + neg_table["Window_Start"].astype(str)
                  + "_" + neg_table["Window_End"].astype(str))
        neg_table.loc[dup, "ID_Peptide"] = neg_table.loc[dup, "ID_Peptide"] + suffix[dup]
    neg_table["group_id"] = neg_table["Parent_UniProt_ID"].astype(str)

    master = pd.concat([pos_table, neg_table], ignore_index=True)
    master = merge_groups_on_whole_table(master, max(1, (os.cpu_count() or 2) - 1))

    feats = master["sequence"].apply(physchem)
    master["charge_net"] = feats.apply(lambda t: t[0])
    master["gravy"] = feats.apply(lambda t: t[1])
    master["frac_KR"] = feats.apply(lambda t: t[2])

    assign_split(master)
    add_amp_sets(master)

    all_cols = MAIN_COLS + TARGET_EXTRA_COLS + AMP_SET_COLS + OTHER_COLS
    master = master.reindex(columns=all_cols)
    master.to_csv(out_dir / "master_table.csv", index=False)

    print(f"\nmaster table saved: {len(master)} rows")
    print(f"positives: {(master.label == 1).sum()}")
    print(f"negatives: {(master.label == 0).sum()}")

    print("\ncontrol report")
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

    split_per_group = master.groupby("group_id")["split"].nunique()
    print(f"\ngroups in both sets: {int((split_per_group > 1).sum())}")

    print("\nregression labels by split:")
    reg_cols = ["MIC_Gram_pos_log10", "MIC_Gram_neg_log10", "MIC_fungal_log10",
                "MIC_Calbicans_log10", "HC50_log10", "SI_pos_log10", "SI_neg_log10"]
    print(master.groupby("split")[reg_cols].count().to_string())

    print("\nclassification labels by split (0 / 1):")
    for col in ["Toxic", "Toxic_human", "Antifungal_Calbicans", "Active_Gram_pos", "Active_Gram_neg",
                "Active_fungal"]:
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

    print("\nmeans of the matched properties (dev part), the matched negatives should be close to the AMPs:")
    dev_rows = master[master.split == "dev"]
    means = {
        "strong AMPs": dev_rows[(dev_rows.label == 1) & (dev_rows.Strong_AMP == 1)],
        "negatives, same lengths": dev_rows[(dev_rows.label == 0) & (dev_rows[f"amp_set_1to{amp_neg_ratios[0]:g}"] == 1)],
        "negatives, matched": dev_rows[(dev_rows.label == 0) & (dev_rows.amp_set_matched == 1)],
    }
    print(pd.DataFrame({k: v[matched_negative_features].mean() for k, v in means.items()}).T.round(2).to_string())
    print("\nhc50 module (human erythrocytes), labeled peptides by split:")
    print(master.groupby("split")[["HC50_human_log10", "HC50_human_exact_log10"]].count().to_string())

    print(f"\nsaved: {out_dir / 'master_table.csv'}")

if __name__ == "__main__":
    main()
