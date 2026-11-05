# keeps the positives with standard amino acids and a length of 5 to 100 aa, writes the fasta for cd-hit

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from config import out_dir, short_len_max
from utils import hamming_le1

out_dir.mkdir(parents=True, exist_ok=True)

def build_micro_clusters(seqs):
    # group short sequences skipped by ccd-hit(same length, hamming distance <= 1)
    # merge connected neighbours, sequences without neighbours get their own id
    parent = {s: s for s in seqs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # compare only sequences of the same length
    by_len = {}
    for s in seqs:
        by_len.setdefault(len(s), []).append(s)

    for group in by_len.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if hamming_le1(group[i], group[j]):
                    parent[find(group[i])] = find(group[j])

    # give every group a number
    root_to_id = {}
    result = {}
    for s in seqs:
        r = find(s)
        if r not in root_to_id:
            root_to_id[r] = f"micro_cluster_{len(root_to_id)}"
        result[s] = root_to_id[r]
    return result


def main():
    pos = pd.read_csv(out_dir / "positives_merged.csv")
    mic = pd.read_csv(out_dir / "mic_aggregated.csv")
    hc50 = pd.read_csv(out_dir / "hc50_merged.csv")

    # sequences with at least one mic or hc50 measurement
    has_mic = set(mic.loc[mic.MIC_total_count.fillna(0) > 0, "sequence"])
    has_hc50 = set(hc50.loc[hc50.HC50_count.fillna(0) > 0, "sequence"])
    measured = has_mic | has_hc50

    # short peptides stay only if they have a measurement
    is_short = pos.length <= short_len_max
    has_measurement = pos.sequence.isin(measured)
    keep = ~is_short | has_measurement

    filtered = pos[keep].copy().reset_index(drop=True)

    print("length filter for positives")
    print(f"before filter:                 {len(pos)}")
    print(f"short (<= {short_len_max} aa):            {int(is_short.sum())}")
    print(f"  with measurement, kept:      {int((is_short & has_measurement).sum())}")
    print(f"  without measurement, removed: {int((is_short & ~has_measurement).sum())}")
    print(f"after filter:                  {len(filtered)}")

    # micro-clusters for the short ones
    short_seqs = filtered.loc[filtered.length <= short_len_max, "sequence"].tolist()
    micro = build_micro_clusters(short_seqs)
    filtered["Micro_Cluster"] = filtered["sequence"].map(micro)

    print(f"\nshort sequences in micro-clusters: {len(short_seqs)}")
    print(f"number of micro-clusters:          {len(set(micro.values()))}")

    filtered.to_csv(out_dir / "positives_filtered.csv", index=False)

    # fasta for cd-hit, all filtered sequences (cd-hit skips the short ones itself)
    fasta_path = out_dir / "positives_for_cdhit.fasta"
    with open(fasta_path, "w") as f:
        for _, row in filtered.iterrows():
            f.write(f">{row['seq_id']}\n{row['sequence']}\n")

    print(f"\nsaved: {out_dir / 'positives_filtered.csv'}")
    print(f"saved: {fasta_path}")


if __name__ == "__main__":
    main()