import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from config import out_dir, amp_neg_ratios

# compare peptide length distributions with the two-sample Kolmogorov-Smirnov test
# D measures the largest difference between cumulative distributions; p does not prove equality
# interpret p > 0.05 as no detected difference; with large samples, also consider D
# p values are approximate because sequence lengths are discrete

BLUE, PINK = "#4c78b8", "#e377a8"

def fasta_lengths(path):
    lengths, current = [], 0
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if current:
                    lengths.append(current)
                current = 0
            else:
                current += len(line.strip())
    if current:
        lengths.append(current)
    return np.array(lengths)

def compare(rows, name, a, b, label_a, label_b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    result = ks_2samp(a, b)
    rows.append({"comparison": name, "A": label_a, "n_A": len(a), "median_A": np.median(a),
                 "B": label_b, "n_B": len(b), "median_B": np.median(b),
                 "KS_D": result.statistic, "p_value": result.pvalue})
    return result

def ecdf(ax, values, color, label):
    x = np.sort(values)
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, label=label)

def panel(ax, title, pos, neg, result):
    ecdf(ax, pos, BLUE, f"AMP (n = {len(pos)})")
    ecdf(ax, neg, PINK, f"non-AMP (n = {len(neg)})")
    ax.set_title(title)
    ax.set_xlabel("Sequence length [aa]")
    ax.set_ylabel("Cumulative share")
    ax.text(0.97, 0.05, f"KS D = {result.statistic:.3f}\np = {result.pvalue:.2g}", transform=ax.transAxes,
            ha="right", va="bottom", bbox={"facecolor": "white", "edgecolor": "grey"})
    ax.legend(loc="center right")

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False,
                         usecols=["label", "length", "split", "Strong_AMP", "amp_set_matched"]
                         + [f"amp_set_1to{r:g}" for r in amp_neg_ratios])
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # compare all positive and negative peptides
    pos, neg = master[master.label == 1]["length"], master[master.label == 0]["length"]
    result = compare(rows, "all AMPs against all negatives", pos, neg, "AMP", "non-AMP")
    panel(axes[0], "All peptides of the table", pos.values, neg.values, result)

    # compare module 1 datasets
    first = f"amp_set_1to{amp_neg_ratios[0]:g}"
    sets = {f"module 1, 1:{amp_neg_ratios[0]:g}": first, "module 1, harder negatives": "amp_set_matched"}
    for name, column in sets.items():
        for part, mask in (("dev", master.split == "dev"), ("test", master.split == "final_test"),
                           ("dev + test", master.split.notna())):
            sub = master[(master[column] == 1) & mask]
            p, n = sub[sub.label == 1]["length"], sub[sub.label == 0]["length"]
            result = compare(rows, f"{name}, {part}", p, n, "AMP", "non-AMP")
            if name.startswith("module 1, 1:") and part == "dev + test":
                panel(axes[1], f"Dataset of module 1 ({name.split(', ')[1]})", p.values, n.values, result)

    # compare dev and test lengths within each class
    for cls, cls_name in ((1, "AMP"), (0, "non-AMP")):
        dev = master[(master.label == cls) & (master.split == "dev")]["length"]
        test = master[(master.label == cls) & (master.split == "final_test")]["length"]
        compare(rows, f"split, all {cls_name}", dev, test, "dev", "test")

    # compare long positives with filtered negative sequences
    positives = out_dir / "positives_filtered.csv"
    if positives.exists():
        pos_long = pd.read_csv(positives, usecols=["length"])["length"]
        pos_long = pos_long[pos_long > 10]
        for pct in (40, 50, 60):
            path = out_dir / f"sweep_neg_clean_{pct}.fasta"
            if path.exists():
                compare(rows, f"negatives after cd-hit-2d at {pct}%, sequences above 10 aa",
                        pos_long, fasta_lengths(path), "AMP", "non-AMP")

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.assign(p_value=table["p_value"].map(lambda v: f"{v:.2g}")).round(3).to_string(index=False))

    plt.tight_layout()
    plt.savefig(out_dir / "length_ks.png", dpi=300)
    plt.close()
    table.to_csv(out_dir / "length_ks_tests.csv", index=False)
    print(f"\nsaved: length_ks_tests.csv and length_ks.png in {out_dir}")

if __name__ == "__main__":
    main()
