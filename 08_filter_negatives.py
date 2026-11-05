# keeps the negatives that are not similar to any positive

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from Bio import SeqIO
from config import out_dir, short_len_max
from utils import hamming_le1, length_bin, plot_length_distribution
out_dir.mkdir(parents=True, exist_ok=True)

def main():
    neg = pd.read_csv(out_dir / "negatives_raw.csv")
    pos = pd.read_csv(out_dir / "positives_filtered.csv")

    # long negatives: keep the ones that survived cd-hit-2d
    clean_path = out_dir / "negatives_clean.fasta"
    if not clean_path.exists():
        print(f"{clean_path} not found, run cd-hit-2d first")
        return
    clean_seqs = {str(r.seq) for r in SeqIO.parse(str(clean_path), "fasta")}

    long_neg = neg[neg.length > short_len_max]
    long_ok = long_neg[long_neg.sequence.isin(clean_seqs)]

    # short negatives: drop those within hamming distance 1 of any short amp
    short_neg = neg[neg.length <= short_len_max]
    short_amps = {}
    for seq in pos.loc[pos.length <= short_len_max, "sequence"]:
        short_amps.setdefault(len(seq), []).append(seq)

    def is_far_from_amps(seq):
        return not any(hamming_le1(seq, a) for a in short_amps.get(len(seq), []))

    short_ok = short_neg[short_neg.sequence.apply(is_far_from_amps)]

    final = pd.concat([long_ok, short_ok], ignore_index=True)

    print("homology filters for negatives")
    print(f"long:  {len(long_neg):6d} -> {len(long_ok):6d} (cd-hit-2d)")
    print(f"short: {len(short_neg):6d} -> {len(short_ok):6d} (hamming <= 1)")
    print(f"total: {len(neg):6d} -> {len(final):6d}")
    print(f"positives: {len(pos)}  (negatives / positives: {len(final) / len(pos):.2f})")

    # how many windows were lost in each length group
    before = neg["length"].apply(length_bin).value_counts()
    after = final["length"].apply(length_bin).value_counts()
    bins_order = ["<=10", "11-20", "21-30", "31-50", "51-100"]
    table = pd.DataFrame({
        "before": before.reindex(bins_order).fillna(0).astype(int),
        "after": after.reindex(bins_order).fillna(0).astype(int),
        "AMP": pos["length"].apply(length_bin).value_counts().reindex(bins_order).fillna(0).astype(int),
    })
    table["removed_%"] = ((1 - table["after"] / table["before"]) * 100).round(1)
    print("\nlength groups:")
    print(table.to_string())

    print("\nlength comparison (AMP vs non-AMP):")
    comp = pd.DataFrame({
        "AMP": pos["length"].describe(percentiles=[.1, .25, .5, .75, .9]),
        "non-AMP": final["length"].describe(percentiles=[.1, .25, .5, .75, .9]),
    }).round(1)
    print(comp.to_string())

    final.to_csv(out_dir / "negatives_filtered.csv", index=False)
    plot_length_distribution(
        pos["length"], final["length"],
        "Length distribution after homology filtering: AMP vs non-AMP",
        out_dir / "length_distribution_filtered.png")

    print(f"\nsaved: {out_dir / 'negatives_filtered.csv'}")
    print(f"saved: {out_dir / 'length_distribution_filtered.png'}")


if __name__ == "__main__":
    main()