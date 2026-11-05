# writes the negatives longer than 10 aa to a fasta file for cd-hit-2d

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import out_dir, short_len_max
out_dir.mkdir(parents=True, exist_ok=True)

def main():
    neg = pd.read_csv(out_dir / "negatives_raw.csv")

    # cd-hit skips sequences up to 10 aa so the short ones are filtered separately (08)
    long_neg = neg[neg.length > short_len_max]
    short_neg = neg[neg.length <= short_len_max]

    print(f"negatives in total:    {len(neg)}")
    print(f"long (> {short_len_max} aa):        {len(long_neg)}  -> cd-hit-2d")
    print(f"short (<= {short_len_max} aa):      {len(short_neg)}  -> hamming filter (08)")

    # only the sequences go to the fasta, the ids do not matter
    fasta_path = out_dir / "negatives_raw_long.fasta"
    with open(fasta_path, "w") as f:
        for i, seq in enumerate(long_neg["sequence"]):
            f.write(f">neg_{i}\n{seq}\n")
    print(f"\nsaved: {fasta_path}")

if __name__ == "__main__":
    main()