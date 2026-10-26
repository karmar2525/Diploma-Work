import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from Bio import SeqIO

from config import out_dir
from run_all import find_tool, WORD_SIZE

THRESHOLDS = (0.4, 0.5, 0.6)
SHORT_MAX = 10


def load_module(path):
    # 05c ma nazwe zaczynajaca sie od cyfry, wiec nie da sie jej zaimportowac zwykla skladnia
    spec = importlib.util.spec_from_file_location("finalize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plot_sweep(pos_lengths, neg_lengths, pct, path):
    bins = list(range(0, 105, 5))
    plt.figure(figsize=(8, 5))
    plt.hist(pos_lengths, bins=bins, density=True, alpha=0.6, label="AMP (label 1)")
    plt.hist(neg_lengths, bins=bins, density=True, alpha=0.6, label="non-AMP (label 0)")
    plt.xlabel("Sequence length [aa]")
    plt.ylabel("Density")
    plt.title(f"Length distribution after CD-HIT-2D, {pct}% threshold: AMP vs non-AMP")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    fin = load_module(os.path.join(here, "08_filter_negatives.py"))

    neg = pd.read_csv(out_dir / "negatives_final.csv")
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    tool = find_tool("cd-hit-2d")

    long_neg = neg[neg.length > SHORT_MAX]
    short_neg = neg[neg.length <= SHORT_MAX]

    # krotkie negatywy: filtr Hamminga nie zalezy od progu
    short_amps = {}
    for seq in pos.loc[pos.length <= SHORT_MAX, "sequence"]:
        short_amps.setdefault(len(seq), []).append(seq)
    short_ok = short_neg[short_neg.sequence.apply(
        lambda s: not any(fin.hamming_le1(s, a) for a in short_amps.get(len(s), [])))]

    pos_bins = pos["length"].apply(fin.length_bin).value_counts()
    rows = []

    for thr in THRESHOLDS:
        pct = round(thr * 100)
        clean_path = out_dir / f"sweep_neg_clean_{pct}.fasta"
        print(f"cd-hit-2d {pct}%...")
        subprocess.run([
            tool,
            "-i", str(out_dir / "positives_for_cdhit.fasta"),
            "-i2", str(out_dir / "negatives_raw_long.fasta"),
            "-o", str(clean_path),
            "-c", str(thr), "-n", str(WORD_SIZE[thr]), "-d", "0",
        ], check=True, stdout=subprocess.DEVNULL)

        clean_seqs = {str(r.seq) for r in SeqIO.parse(str(clean_path), "fasta")}
        long_ok = long_neg[long_neg.sequence.isin(clean_seqs)]
        final = pd.concat([long_ok, short_ok], ignore_index=True)

        plot_sweep(pos["length"], final["length"], pct,
                   out_dir / f"length_distribution_sweep_{pct}.png")

        before = neg["length"].apply(fin.length_bin).value_counts()
        after = final["length"].apply(fin.length_bin).value_counts()

        def removed(bin_name):
            b = before.get(bin_name, 0)
            return round((1 - after.get(bin_name, 0) / b) * 100, 1) if b else float("nan")

        rows.append({
            "prog_%": pct,
            "negatywy": len(final),
            "neg/poz": round(len(final) / len(pos), 2),
            "mediana_neg": final["length"].median(),
            "srednia_neg": round(final["length"].mean(), 1),
            "usuniete_%_11-20": removed("11-20"),
            "usuniete_%_21-30": removed("21-30"),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "threshold_sweep.csv", index=False)

    print(f"\nAMP: {len(pos)}, mediana dlugosci {pos['length'].median()}, "
          f"srednia {pos['length'].mean():.1f}")
    print(f"AMP w przedziale 11-20 aa: {pos_bins.get('11-20', 0)}\n")
    print(summary.to_string(index=False))
    print(f"\nzapisano: {out_dir / 'threshold_sweep.csv'}")
    print("zapisano histogramy: length_distribution_sweep_40.png, _50.png, _60.png")


if __name__ == "__main__":
    main()