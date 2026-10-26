import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bisect
import random

import pandas as pd
from Bio import SeqIO

from config import data_dir, out_dir, negative_files, standard_aa, random_seed
from utils import clean_seq, plot_length_distribution

out_dir.mkdir(parents=True, exist_ok=True)

random.seed(random_seed)


def load_proteins():
    # load the whole proteins and remove duplicates
    proteins = []
    seen = set()
    n_encoding = n_nonstd = n_dup = 0

    for source, fname in negative_files.items():
        path = data_dir / fname
        if not path.exists():
            print(f"file missing {path}, skipping")
            continue

        raw = list(SeqIO.parse(str(path), "fasta"))
        print(f"{source:20s}: {len(raw):6d} raw sequences")

        for r in raw:
            seq = clean_seq(r.seq)
            if not seq:
                n_encoding += 1
                continue
            if not set(seq) <= standard_aa:
                n_nonstd += 1
                continue
            if seq in seen:
                n_dup += 1
                continue
            seen.add(seq)
            proteins.append((r.id, seq, source))

    print(f"\nencoding error / empty: {n_encoding}")
    print(f"non-standard aa: {n_nonstd}")
    print(f"duplicates: {n_dup}")
    print(f"unique proteins: {len(proteins)}")
    return proteins


def parent_accession(protein_id):
    # sp|P12345|NAME_HUMAN gives P12345
    parts = protein_id.split("|")
    return parts[1] if len(parts) >= 2 else protein_id


def cut_windows(proteins, target_lengths, pos_seqs):
    # for every length from the amp distribution pick a protein and cut a window of that length
    # first try proteins that were not used yet, only then allow reusing them
    proteins = sorted(proteins, key=lambda p: len(p[1]))
    lens = [len(p[1]) for p in proteins]

    used = {}
    windows = {}
    n_failed = 0

    for L in target_lengths:
        # proteins shorter than the window are not possible
        lo = bisect.bisect_left(lens, L)
        if lo >= len(proteins):
            n_failed += 1
            continue

        done = False
        for attempt in range(60):
            idx = random.randrange(lo, len(proteins))
            if idx in used and attempt < 40:
                continue

            pid, seq, source = proteins[idx]
            start = random.randint(0, len(seq) - L)
            window = seq[start:start + L]

            # skip windows that are the same as an amp or as another window
            if window in pos_seqs or window in windows:
                continue

            windows[window] = {
                "seq_id": pid,
                "sequence": window,
                "length": L,
                "Parent_UniProt_ID": parent_accession(pid),
                "Window_Start": start + 1,
                "Window_End": start + L,
                "Subcellular_Location": source,
                "Biological_Process": None,
                "label": 0,
            }
            used[idx] = used.get(idx, 0) + 1
            done = True
            break

        if not done:
            n_failed += 1

    n_reused = sum(1 for c in used.values() if c > 1)
    return list(windows.values()), n_failed, n_reused


def main():
    proteins = load_proteins()

    # lengths of the windows come from the lengths of the amps
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    target_lengths = pos["length"].tolist()
    random.shuffle(target_lengths)
    pos_seqs = set(pos["sequence"])
    print(f"\npositives: {len(pos)}")

    rows, n_failed, n_reused = cut_windows(proteins, target_lengths, pos_seqs)

    negatives = pd.DataFrame(rows)
    print(f"windows cut: {len(negatives)}")
    print(f"failed (no protein or window): {n_failed}")
    print(f"proteins used more than once: {n_reused}")

    negatives.to_csv(out_dir / "negatives_raw.csv", index=False)

    # check that the lengths of both classes match
    print("\nlength comparison (AMP vs non-AMP):")
    comp = pd.DataFrame({
        "AMP": pos["length"].describe(percentiles=[.1, .25, .5, .75, .9]),
        "non-AMP": negatives["length"].describe(percentiles=[.1, .25, .5, .75, .9]),
    }).round(1)
    print(comp.to_string())

    plot_length_distribution(
        pos["length"], negatives["length"],
        "Length distribution before homology filtering: AMP vs non-AMP",
        out_dir / "length_distribution_before_filter.png")

    print("\nsubcellular location:")
    print(negatives["Subcellular_Location"].value_counts().to_string())
    print(f"\nsaved: {out_dir / 'negatives_raw.csv'}")
    print(f"saved: {out_dir / 'length_distribution_before_filter.png'}")


if __name__ == "__main__":
    main()