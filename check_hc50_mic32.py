import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import out_dir

BLUE, PINK = "#4c78b8", "#e377a8"
MIC_LIMIT = 32.0    # ug/ml, a peptide counts as strongly active below this
TRIM = 0.025        # share of the HC50 values cut from each end (0.025 = 2.5% low and 2.5% high)

LOWER_CODES = ["<", "≤", "<="]    # the true value is below the number
UPPER_CODES = [">", "≥", ">="]    # the true value is above the number


def load_module(path):
    # 09 has a name starting with a digit, so it cannot be imported with a normal import
    spec = importlib.util.spec_from_file_location("labels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def human_peptides(hc, labels):
    # one row per peptide with a measurement on human erythrocytes
    rows = []
    for seq, grp in hc[hc.human].groupby("sequence"):
        cens = grp["hc50_censor"].fillna("").astype(str).str.strip().values
        is_bound = np.isin(cens, LOWER_CODES + UPPER_CODES)
        rows.append({"sequence": seq,
                     "hc50": labels.interval_estimate(grp["hc50_ugml"].values, cens),
                     "has_exact": bool((~is_bound).any())})
    d = pd.DataFrame(rows)
    d["log_hc50"] = np.log10(d["hc50"])
    return d


def print_summary(name, d):
    n_exact = int(d.has_exact.sum())
    print(f"\n{name}: {len(d)} human peptides, {n_exact} with an exact value, "
          f"{len(d) - n_exact} only bounds")
    for label, values in [("all values", d["log_hc50"]), ("exact values only", d.loc[d.has_exact, "log_hc50"])]:
        lo, hi = values.quantile(TRIM), values.quantile(1 - TRIM)
        kept = int(((values >= lo) & (values <= hi)).sum())
        print(f"  {TRIM * 100:g}% cut on {label}: {10 ** lo:.1f} to {10 ** hi:.1f} ug/ml, "
              f"{kept} of {len(values)} stay")


def plot_species(hc, title, path):
    cells = hc["cell"].value_counts().head(8)
    colors = [BLUE if c == "human" else PINK for c in cells.index]
    plt.figure(figsize=(8, 5))
    plt.barh(cells.index[::-1], cells.values[::-1], color=colors[::-1])
    plt.xlabel("Number of HC50 measurements")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_distribution(d, title, path):
    lo, hi = d["log_hc50"].quantile(TRIM), d["log_hc50"].quantile(1 - TRIM)
    bins = np.linspace(d["log_hc50"].min(), d["log_hc50"].max(), 30)
    plt.figure(figsize=(8, 5))
    plt.hist([d.loc[d.has_exact, "log_hc50"], d.loc[~d.has_exact, "log_hc50"]], bins=bins,
             stacked=True, color=[BLUE, PINK], label=["exact value", "only a bound (> or <)"])
    plt.axvline(lo, color="black", linestyle="--", linewidth=1)
    plt.axvline(hi, color="black", linestyle="--", linewidth=1,
                label=f"{TRIM * 100:g}% cut on both sides")
    plt.xlabel("log10 HC50 [µg/ml]")
    plt.ylabel("Number of peptides")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    labels = load_module(os.path.join(here, "09_build_labels.py"))

    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    pos_seqs = set(labels.norm_seq(pos["sequence"]))

    # ---- hc50: all peptides with a measurement, and only those that are in our AMP set ----
    hc_all, _, _ = labels.load_hc50_raw()
    hc_all = hc_all[hc_all.hc50_ugml.notna() & (hc_all.hc50_ugml > 0)].copy()
    hc_all["human"] = hc_all["target_cell"].apply(labels.is_human_cell)
    hc_all["cell"] = (hc_all["target_cell"].astype(str).str.lower()
                      .str.replace("erythrocytes", "", regex=False).str.strip())
    hc_amp = hc_all[hc_all["sequence"].isin(pos_seqs)]

    for name, hc in [("our AMPs only", hc_amp), ("all peptides with an HC50", hc_all)]:
        print(f"\n=== {name} ===")
        print(f"measurements: {len(hc)}, on human erythrocytes: {int(hc.human.sum())}, "
              f"peptides: {hc.sequence.nunique()}")
        print(hc["cell"].value_counts().head(6).to_string())

    d_amp = human_peptides(hc_amp, labels)
    d_all = human_peptides(hc_all, labels)
    print_summary("our AMPs only", d_amp)
    print_summary("all peptides with an HC50", d_all)

    # peptide level table for the hc50 module
    d_all["in_our_amps"] = d_all["sequence"].isin(pos_seqs)
    d_all.to_csv(out_dir / "hc50_human_table.csv", index=False)

    plot_species(hc_amp, "HC50 measurements by erythrocyte species (our AMPs)",
                 out_dir / "hc50_species.png")
    plot_species(hc_all, "HC50 measurements by erythrocyte species (all peptides)",
                 out_dir / "hc50_species_all.png")
    plot_distribution(d_amp, "HC50 on human erythrocytes (our AMPs)",
                      out_dir / "hc50_distribution_human.png")
    plot_distribution(d_all, "HC50 on human erythrocytes (all peptides)",
                      out_dir / "hc50_distribution_human_all.png")

    # ---- mic: how many peptides are below the limit ----
    mic = pd.read_csv(out_dir / "mic_raw.csv")
    mic["sequence"] = labels.norm_seq(mic["sequence"])
    mic = mic[mic.sequence.isin(pos_seqs) & mic.mic_ugml.notna() & (mic.mic_ugml > 0)].copy()
    c = mic["mic_censor"].fillna("").astype(str).str.strip()
    is_upper = c.isin(UPPER_CODES)    # ">128" says nothing about being below the limit

    print(f"\n=== MIC ===\n{mic.sequence.nunique()} peptides with a measurement")
    for limit in (16, 25, 32, 64):
        good = ~is_upper & (mic.mic_ugml <= limit)
        n = mic.loc[good, "sequence"].nunique()
        print(f"  at least one MIC <= {limit} ug/ml: {n} peptides")

    good = ~is_upper & (mic.mic_ugml <= MIC_LIMIT)
    g = mic[good]
    fungal = g["target_species"].apply(labels.is_fungal)
    print(f"\nMIC <= {MIC_LIMIT:g} ug/ml, {g.sequence.nunique()} peptides, of them against")
    print(f"  Gram-positive bacteria: {g[g.gram_type == 'pos'].sequence.nunique()}")
    print(f"  Gram-negative bacteria: {g[g.gram_type == 'neg'].sequence.nunique()}")
    print(f"  fungi:                  {g[fungal].sequence.nunique()}")
    both = set(g.sequence) & set(d_amp.sequence)
    print(f"  also with a human HC50: {len(both)}")

    print(f"\nsaved in {out_dir}: hc50_human_table.csv and the plots hc50_species*.png, hc50_distribution_human*.png")


if __name__ == "__main__":
    main()