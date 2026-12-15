import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import re
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import data_dir, out_dir, random_seed, esm_model_name, amp_neg_ratios, negative_files
from evaluation import run_classification_task
from utils import (AMINO_ACIDS, add_composition, all_pairs, connected_groups, load_embeddings, make_aligner,
                   sequence_identity as identity)


BLUE, PINK, GREY = "#4c78b8", "#e377a8", "#9a9a9a"
TAG = esm_model_name.split("/")[-1]
N_FOLDS = 5
TOP_CANDIDATES = 3
LEVELS = (0.4, 0.6)


def load_rows(ratio):
    column = f"amp_set_1to{ratio:g}"
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    if column not in master.columns:
        sys.exit(f"there is no column {column} in master_table.csv")
    rows = add_composition(master[master[column] == 1].reset_index(drop=True))
    return master, rows


def fold_numbers(rows):
    fold = np.zeros(len(rows), dtype=int)
    dev_idx = np.where(rows["split"] == "dev")[0]
    dev = rows.iloc[dev_idx]
    splits = GroupKFold(n_splits=N_FOLDS).split(
        np.zeros(len(dev)), dev["label"].astype(int).values, dev["group_id"].values)
    for number, (_, val) in enumerate(splits, start=1):
        fold[dev_idx[val]] = number
    return fold


def composition_report(rows):
    dev = rows[rows["split"] == "dev"]
    cols = [f"frac_{a}" for a in AMINO_ACIDS]
    mean = dev.groupby("label")[cols].mean() * 100
    table = pd.DataFrame({"AMP": mean.loc[1].values, "non-AMP": mean.loc[0].values},
                         index=list(AMINO_ACIDS))
    table["AMP / non-AMP"] = table["AMP"] / table["non-AMP"]

    print("\n1. amino acid composition (mean % of the sequence, dev part)")
    print(table.sort_values("AMP / non-AMP", ascending=False).round(2).to_string())

    x = np.arange(len(AMINO_ACIDS))
    plt.figure(figsize=(9, 5))
    plt.bar(x - 0.2, table["AMP"], width=0.4, color=BLUE, label="AMP (label 1)")
    plt.bar(x + 0.2, table["non-AMP"], width=0.4, color=PINK, label="non-AMP (label 0)")
    plt.xticks(x, list(AMINO_ACIDS))
    plt.ylabel("Mean share in the sequence [%]")
    plt.title("Amino acid composition of the two classes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "audit_composition.png", dpi=300)
    plt.close()

    make_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    run_classification_task("composition alone against length alone (dev, 5-fold by group)",
                            dev, "label", {"composition only": cols, "length only": ["length"]},
                            {"logistic regression": make_lr})


def read_fasta_organisms(path):
    pattern = re.compile(r"^>\w+\|([^|]+)\|\S+.*? OS=(.+?) OX=")
    organisms = {}
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                m = pattern.match(line)
                if m:
                    organisms[m.group(1)] = m.group(2)
    return organisms


def origin_report(master, rows):
    print("\n2. where the sequences come from")

    pos_module = rows[rows["label"] == 1]["source_dbs"].value_counts()
    pos_all = master[master["label"] == 1]["source_dbs"].value_counts()
    table = pd.DataFrame({"strong AMPs (module 1)": pos_module,
                          "all AMPs": pos_all}).fillna(0).astype(int)
    table = table.sort_values("all AMPs", ascending=False).head(10)
    print("databases of the positives (source_dbs):")
    print(table.to_string())

    fasta = data_dir / list(negative_files.values())[0]
    if not fasta.exists():
        print(f"\nno file {fasta}, the species of the negatives are skipped")
        return None

    organisms = read_fasta_organisms(fasta)
    background = Counter(organisms.values())
    neg = rows[rows["label"] == 0].copy()
    neg["organism"] = neg["Parent_UniProt_ID"].map(organisms)
    counts = neg["organism"].fillna("unknown").value_counts()

    n = len(neg)
    print(f"\nspecies of the {n} negatives: {counts.size} different species, "
          f"the 5 most common cover {counts.head(5).sum() / n * 100:.0f}% of them")
    top = pd.DataFrame({"negatives": counts.head(12),
                        "share %": (counts.head(12) / n * 100).round(1)})
    top["share in all cytoplasmic proteins %"] = [
        round(background.get(name, 0) / max(sum(background.values()), 1) * 100, 1)
        for name in top.index]
    print(top.to_string())
    counts.to_csv(out_dir / "audit_negative_organisms.csv", header=["negatives"])

    plt.figure(figsize=(8, 5))
    show = counts.head(12)
    plt.barh(show.index[::-1], show.values[::-1], color=PINK)
    plt.xlabel("Number of negatives")
    plt.title("Species of the negatives (12 most common)")
    plt.tight_layout()
    plt.savefig(out_dir / "audit_negative_organisms.png", dpi=300)
    plt.close()
    return neg["organism"]


def score_matrix(aligner, queries, refs, same_set):
    lq = np.array([len(s) for s in queries])
    lr = np.array([len(s) for s in refs])
    S = np.full((len(queries), len(refs)), -np.inf, dtype=np.float32)
    for i, q in enumerate(queries):
        start = i + 1 if same_set else 0
        for j in range(start, len(refs)):
            value = aligner.score(q, refs[j]) / max(lq[i], lr[j])
            S[i, j] = value
            if same_set:
                S[j, i] = value
    return S


def best_identity(aligner, query, refs, score_row, candidates):
    if len(candidates) == 0:
        return np.nan, -1
    order = np.argsort(-score_row[candidates])[:TOP_CANDIDATES]
    best = max(((identity(aligner, query, refs[candidates[o]]), candidates[o]) for o in order))
    return best


def summarize(comparison, query, reference, values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    row = {"comparison": comparison, "query": query, "reference": reference, "n": len(v),
           "median": np.median(v), "p90": np.percentile(v, 90), "max": v.max()}
    for level in LEVELS:
        row[f"share >= {level:.0%}"] = (v >= level).mean()
    return row


def identity_report(rows):
    print("\n3. maximum identity to the training sequences")
    aligner = make_aligner()

    dev = rows[rows["split"] == "dev"].reset_index(drop=True)
    test = rows[rows["split"] == "final_test"].reset_index(drop=True)
    dev_seqs, test_seqs = dev["sequence"].tolist(), test["sequence"].tolist()
    y_dev = dev["label"].astype(int).values
    y_test = test["label"].astype(int).values
    print(f"dev: {len(dev)} sequences, test: {len(test)} sequences")

    start = time.time()
    S_dev = score_matrix(aligner, dev_seqs, dev_seqs, same_set=True)
    print(f"scores dev x dev: {time.time() - start:.0f} s")
    S_test = score_matrix(aligner, test_seqs, dev_seqs, same_set=False)
    print(f"scores test x dev: {time.time() - start:.0f} s")

    cv_same = np.full(len(dev), np.nan)
    cv_other = np.full(len(dev), np.nan)
    cv_partner = np.full(len(dev), -1)
    splits = GroupKFold(n_splits=N_FOLDS).split(np.zeros(len(dev)), y_dev, dev["group_id"].values)
    for number, (train, val) in enumerate(splits, start=1):
        train_by_class = {1: train[y_dev[train] == 1], 0: train[y_dev[train] == 0]}
        for i in val:
            cv_same[i], cv_partner[i] = best_identity(
                aligner, dev_seqs[i], dev_seqs, S_dev[i], train_by_class[y_dev[i]])
            cv_other[i], _ = best_identity(
                aligner, dev_seqs[i], dev_seqs, S_dev[i], train_by_class[1 - y_dev[i]])
        print(f"fold {number} done, {time.time() - start:.0f} s")

    dev_by_class = {1: np.where(y_dev == 1)[0], 0: np.where(y_dev == 0)[0]}
    test_same = np.full(len(test), np.nan)
    test_other = np.full(len(test), np.nan)
    test_partner = np.full(len(test), -1)
    for i in range(len(test)):
        test_same[i], test_partner[i] = best_identity(
            aligner, test_seqs[i], dev_seqs, S_test[i], dev_by_class[y_test[i]])
        test_other[i], _ = best_identity(
            aligner, test_seqs[i], dev_seqs, S_test[i], dev_by_class[1 - y_test[i]])
    print(f"test done, {time.time() - start:.0f} s")

    results = {"validation vs training (cv)": (y_dev, cv_same, cv_other),
               "test vs dev": (y_test, test_same, test_other)}
    summary = []
    for name, (labels, same, other) in results.items():
        for cls, cls_name in ((1, "AMP"), (0, "non-AMP")):
            mask = labels == cls
            other_name = "non-AMP" if cls == 1 else "AMP"
            summary.append(summarize(name, cls_name, f"{cls_name} (same class)", same[mask]))
            summary.append(summarize(name, cls_name, f"{other_name} (other class)", other[mask]))
    summary = pd.DataFrame(summary)
    print("\n(identity 1.0 = the same sequence, the QMAP paper keeps the test below 0.6)")
    print(summary.round(2).to_string(index=False))
    summary.to_csv(out_dir / "audit_max_identity_summary.csv", index=False)

    columns = ["ID_Peptide", "sequence", "group_id", "Cluster_ID_40", "Cluster_ID_70", "source_dbs"]
    pair_tables = []
    for name, query, reference, partner, same in (
            ("validation vs training (cv)", dev, dev, cv_partner, cv_same),
            ("test vs dev", test, dev, test_partner, test_same)):
        keep = np.where(partner >= 0)[0]
        left = query.iloc[keep][columns].reset_index(drop=True).add_prefix("query_")
        right = reference.iloc[partner[keep]][columns].reset_index(drop=True).add_prefix("partner_")
        table = pd.concat([left, right], axis=1)
        table.insert(0, "comparison", name)
        table.insert(1, "label", query.iloc[keep]["label"].values)
        table.insert(2, "identity", same[keep])
        pair_tables.append(table)
    pairs = pd.concat(pair_tables, ignore_index=True).sort_values("identity", ascending=False)
    pairs.to_csv(out_dir / "audit_identity_pairs.csv", index=False)

    close = pairs[(pairs["label"] == 1) & (pairs["identity"] >= 0.6)]
    different_cluster = close["query_Cluster_ID_40"].astype(str) != close["partner_Cluster_ID_40"].astype(str)
    print(f"\nAMPs with a partner of identity >= 0.6 in the training part: {len(close)}")
    print(f"  of them in a different CD-HIT 40% cluster than the partner: {int(different_cluster.sum())}")
    print(f"  of them in a different group_id than the partner: "
          f"{int((close['query_group_id'].astype(str) != close['partner_group_id'].astype(str)).sum())}")
    example = close.head(8)[["identity", "query_sequence", "partner_sequence",
                             "query_Cluster_ID_40", "partner_Cluster_ID_40"]]
    print("examples:")
    print(example.round(2).to_string(index=False))

    bins = np.linspace(0, 1, 26)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for r, (name, (labels, same, other)) in enumerate(results.items()):
        for c, (cls, cls_name, color) in enumerate(((1, "AMP", BLUE), (0, "non-AMP", PINK))):
            ax = axes[r, c]
            mask = labels == cls
            ax.hist(same[mask][~np.isnan(same[mask])], bins=bins, alpha=0.7, color=color,
                    label="same class")
            ax.hist(other[mask][~np.isnan(other[mask])], bins=bins, alpha=0.5, color=GREY,
                    label="other class")
            for level in LEVELS:
                ax.axvline(level, color="black", linestyle="--", linewidth=1)
            ax.set_title(f"{cls_name}: {name}")
            ax.legend()
            if r == 1:
                ax.set_xlabel("Maximum identity to the training sequences")
            if c == 0:
                ax.set_ylabel("Number of sequences")
    plt.tight_layout()
    plt.savefig(out_dir / "audit_max_identity.png", dpi=300)
    plt.close()


def umap_report(rows, organism):
    print("\n4. UMAP of the embeddings")
    try:
        import umap
    except ImportError:
        print("umap-learn is not installed, run: pip install umap-learn")
        return

    emb_path = out_dir / f"embeddings_{TAG}.npz"
    if not emb_path.exists():
        print(f"no file {emb_path}, run 14_embed_esm2.py first")
        return
    emb = load_embeddings(emb_path).drop_duplicates("ID_Peptide")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    data = rows.merge(emb, on="ID_Peptide", how="left")
    if len(data) != len(rows) or data[emb_cols].isna().any().any():
        print("some sequences have no embedding, or the ids are not unique, skipping")
        return

    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                   random_state=random_seed).fit_transform(data[emb_cols].values)
    pd.DataFrame({"ID_Peptide": data["ID_Peptide"], "x": xy[:, 0], "y": xy[:, 1]}).to_csv(
        out_dir / "audit_umap_coordinates.csv", index=False)

    fold = fold_numbers(rows)
    palette = plt.get_cmap("tab10")

    def categorical(ax, labels, title, colors=None):
        labels = pd.Series(labels).astype(str).values
        names = pd.Series(labels).value_counts().index.tolist()
        for k, name in enumerate(names):
            mask = labels == name
            color = colors[name] if colors else palette(k % 10)
            ax.scatter(xy[mask, 0], xy[mask, 1], s=8, alpha=0.7, color=color, label=name)
        ax.set_title(title)
        ax.legend(markerscale=2, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    classes = np.where(data["label"] == 1, "AMP", "non-AMP")
    categorical(axes[0, 0], classes, "Class", {"AMP": BLUE, "non-AMP": PINK})

    fold_names = np.where(fold == 0, "test", [f"fold {f}" for f in fold])
    categorical(axes[0, 1], fold_names, "Fold of the cross-validation (test = frozen test set)")

    origin = []
    top_species = set()
    if organism is not None:
        top_species = set(organism.dropna().value_counts().head(4).index)
    org_by_row = organism if organism is not None else pd.Series(dtype=object)
    for i, row in data.iterrows():
        if row["label"] == 1:
            dbs = str(row["source_dbs"])
            origin.append("AMP: several databases" if "|" in dbs else f"AMP: {dbs}")
        else:
            species = org_by_row.get(i) if organism is not None else None
            if species is None or pd.isna(species):
                origin.append("non-AMP")
            else:
                origin.append(f"non-AMP: {species}" if species in top_species else "non-AMP: other species")
    names = pd.Series(origin).value_counts().index.tolist()
    amp_names = [n for n in names if n.startswith("AMP")]
    neg_names = [n for n in names if not n.startswith("AMP")]
    origin_colors = {}
    for k, n in enumerate(amp_names):
        origin_colors[n] = plt.get_cmap("Blues")(0.9 - 0.5 * k / max(len(amp_names), 1))
    for k, n in enumerate(neg_names):
        origin_colors[n] = plt.get_cmap("RdPu")(0.9 - 0.55 * k / max(len(neg_names), 1))
    categorical(axes[1, 0], origin, "Origin", origin_colors)

    scatter = axes[1, 1].scatter(xy[:, 0], xy[:, 1], s=8, alpha=0.7, c=data["length"], cmap="viridis")
    fig.colorbar(scatter, ax=axes[1, 1], label="Length [aa]")
    axes[1, 1].set_title("Length")
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_dir / "audit_umap.png", dpi=300)
    plt.close()
    print(f"saved: audit_umap.png and audit_umap_coordinates.csv in {out_dir}")


def umap_negatives_report(master):
    print("\n5. UMAP of the AMPs and the two kinds of negatives")
    try:
        import umap
    except ImportError:
        print("umap-learn is not installed, run: pip install umap-learn")
        return
    emb_path = out_dir / f"embeddings_{TAG}.npz"
    if not emb_path.exists():
        print(f"no file {emb_path}, run 14_embed_esm2.py first")
        return

    amp = master[(master["label"] == 1) & (master["amp_set_1to1"] == 1)]
    same = master[(master["label"] == 0) & (master["amp_set_1to1"] == 1)]
    hard = master[(master["label"] == 0) & (master["amp_set_matched"] == 1)]
    both = set(same["ID_Peptide"]) & set(hard["ID_Peptide"])
    print(f"strong AMPs: {len(amp)}, negatives of the same lengths: {len(same)}, "
          f"harder negatives: {len(hard)}, in both: {len(both)}")

    group = {i: "AMP" for i in amp["ID_Peptide"]}
    group.update({i: "negative, same length" for i in same["ID_Peptide"]})
    group.update({i: "both kinds of negatives" if i in both else "harder negative" for i in hard["ID_Peptide"]})
    rows = master[master["ID_Peptide"].isin(group)][["ID_Peptide"]].copy()
    rows["group"] = rows["ID_Peptide"].map(group)

    emb = load_embeddings(emb_path).drop_duplicates("ID_Peptide")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    data = rows.merge(emb, on="ID_Peptide", how="left")
    if len(data) != len(rows) or data[emb_cols].isna().any().any():
        print("some sequences have no embedding, skipping")
        return
    X = data[emb_cols].values

    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=random_seed).fit_transform(X)
    pd.DataFrame({"ID_Peptide": data["ID_Peptide"], "group": data["group"], "x": xy[:, 0], "y": xy[:, 1]}).to_csv(
        out_dir / "audit_umap_negatives_coordinates.csv", index=False)

    neighbours = NearestNeighbors(n_neighbors=16, metric="cosine").fit(X).kneighbors(X, return_distance=False)[:, 1:]
    is_amp = (data["group"] == "AMP").values
    share = is_amp[neighbours].mean(axis=1)
    summary = []
    for name in ["negative, same length", "harder negative", "both kinds of negatives"]:
        mask = (data["group"] == name).values
        if mask.sum():
            summary.append({"group": name, "n": int(mask.sum()),
                            "mean share of AMPs among the 15 neighbours": round(share[mask].mean(), 3),
                            "median": round(float(np.median(share[mask])), 3)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "audit_umap_negatives_summary.csv", index=False)
    print(summary.to_string(index=False))

    colors = {"AMP": BLUE, "negative, same length": PINK, "harder negative": "#e08a2e",
              "both kinds of negatives": "#7b5aa6"}
    panels = [
        ("All groups", ["negative, same length", "both kinds of negatives", "harder negative", "AMP"]),
        ("AMPs and negatives of the same lengths", ["negative, same length", "both kinds of negatives", "AMP"]),
        ("AMPs and harder negatives", ["harder negative", "both kinds of negatives", "AMP"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (title, names) in zip(axes, panels):
        for name in names:
            mask = (data["group"] == name).values
            if mask.sum():
                ax.scatter(xy[mask, 0], xy[mask, 1], s=8, alpha=0.7, color=colors[name],
                           label=f"{name} ({mask.sum()})")
        ax.set_title(title)
        ax.legend(markerscale=2, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_dir / "audit_umap_negatives.png", dpi=300)
    plt.close()
    print(f"saved: audit_umap_negatives.png, audit_umap_negatives_coordinates.csv and "
          f"audit_umap_negatives_summary.csv in {out_dir}")


def full_table_report(master, workers):
    print("\n6. identity of all pairs of the whole table (positives and negatives together)")
    table = master.reset_index(drop=True)
    print(f"{len(table)} sequences, {workers} processes")
    edges = all_pairs(table["sequence"].tolist(), workers)
    pairs = pd.DataFrame(edges, columns=["i", "j", "identity"])

    label = table["label"].values
    pairs["classes"] = np.where(label[pairs["i"]] + label[pairs["j"]] == 2, "AMP - AMP",
                                np.where(label[pairs["i"]] + label[pairs["j"]] == 0,
                                         "non-AMP - non-AMP", "AMP - non-AMP"))
    pairs["different group"] = (table["group_id"].values[pairs["i"]] != table["group_id"].values[pairs["j"]])
    pairs["dev - test"] = (table["split"].values[pairs["i"]] != table["split"].values[pairs["j"]])

    rows = []
    for threshold in (0.4, 0.5, 0.6):
        part = pairs[pairs["identity"] >= threshold]
        for classes in ["AMP - AMP", "AMP - non-AMP", "non-AMP - non-AMP"]:
            sub = part[part["classes"] == classes]
            rows.append({"identity": threshold, "classes": classes, "pairs": len(sub),
                         "in different groups": int(sub["different group"].sum()),
                         "between dev and test": int(sub["dev - test"].sum())})
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(out_dir / "audit_full_table_summary.csv", index=False)

    joint = connected_groups(len(table), edges, 0.6)
    current = pd.factorize(table["group_id"])[0]
    pairs_of_groups = pd.DataFrame({"joint": joint, "current": current}).drop_duplicates()
    merged = pairs_of_groups.groupby("joint")["current"].nunique()
    mixed = pd.Series(label).groupby(joint).nunique()
    print(f"\ngroups now: {current.max() + 1}, groups of the whole table at 0.6: {joint.max() + 1}")
    print(f"groups of the whole table that join more than one group used now: {int((merged > 1).sum())} "
          f"(they contain {int(merged[merged > 1].sum())} of the groups used now)")
    print(f"groups of the whole table with both AMPs and non-AMPs: {int((mixed > 1).sum())}")

    risky = pairs[(pairs["identity"] >= 0.6) & (pairs["different group"] | pairs["dev - test"])].copy()
    risky["sequence_1"] = table["sequence"].values[risky["i"]]
    risky["sequence_2"] = table["sequence"].values[risky["j"]]
    risky["id_1"] = table["ID_Peptide"].values[risky["i"]]
    risky["id_2"] = table["ID_Peptide"].values[risky["j"]]
    risky.drop(columns=["i", "j"]).to_csv(out_dir / "audit_full_table_pairs.csv", index=False)
    print(f"pairs with an identity of at least 0.6 between two groups or between dev and test: {len(risky)}")
    print(f"saved: audit_full_table_summary.csv and audit_full_table_pairs.csv in {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="checks of the data of the amp module")
    parser.add_argument("--ratio", type=float, default=amp_neg_ratios[0],
                        help="negatives per positive, the set from 10_build_master_table.py")
    parser.add_argument("--skip-identity", action="store_true", help="skip the slow part (3)")
    parser.add_argument("--skip-umap", action="store_true", help="skip the umaps (4 and 5)")
    parser.add_argument("--full-table", action="store_true",
                        help="also run part 6: the identity of all pairs of the whole table (about half an hour)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="number of processes for part 6")
    args = parser.parse_args(argv)

    master, rows = load_rows(args.ratio)
    print(f"module 1 dataset, 1:{args.ratio:g}: {len(rows)} rows "
          f"({(rows['split'] == 'dev').sum()} dev, {(rows['split'] == 'final_test').sum()} test)")

    composition_report(rows)
    organism = origin_report(master, rows)
    if not args.skip_identity:
        identity_report(rows)
    if not args.skip_umap:
        full = pd.Series(index=rows.index, dtype=object)
        if organism is not None:
            full.loc[organism.index] = organism
        umap_report(rows, full if organism is not None else None)
        umap_negatives_report(master)
    if args.full_table:
        full_table_report(master, args.workers)

    print(f"\nall files are in {out_dir}: audit_*.png, audit_*.csv")


if __name__ == "__main__":
    main()
