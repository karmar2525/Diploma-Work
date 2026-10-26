import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from Bio import SeqIO

from config import data_dir, out_dir, positive_files, high_confidence_db
from utils import clean_seq, is_valid_seq

out_dir.mkdir(parents=True, exist_ok=True)


def load_fasta(path):
    records = []
    for r in SeqIO.parse(str(path), "fasta"):
        try:
            records.append((r.id, str(r.seq)))
        except UnicodeDecodeError:
            continue
    return records


def load_dbaasp_csv(path):
    # sequences are in the SEQUENCE column, ids in ID
    df = pd.read_csv(path)
    records = []
    for i, row in df.iterrows():
        seq = str(row["SEQUENCE"]) if pd.notna(row["SEQUENCE"]) else ""
        rid = str(row["ID"]) if "ID" in df.columns else str(i)
        records.append((rid, seq))
    return records


def load_campr4_csv(path):
    # this file sometimes needs latin1
    try:
        df = pd.read_csv(path, encoding="latin1")
    except Exception:
        df = pd.read_csv(path)
    records = []
    for i, row in df.iterrows():
        # the column is spelled Seqence in this file
        seq_col = "Seqence" if "Seqence" in df.columns else "Sequence"
        seq = str(row[seq_col]) if pd.notna(row[seq_col]) else ""
        rid = str(row.get("Camp_ID", i))
        records.append((rid, seq))
    return records


def load_and_filter():
    comparison_rows = []
    records_by_db = {}

    for db, fname in positive_files.items():
        path = data_dir / fname
        if not path.exists():
            comparison_rows.append({"database": db, "status": "file missing"})
            print(f"warning: file missing {path}")
            continue

        # pick the loader based on the file name
        if fname.endswith(".fasta") or fname.endswith(".fa"):
            raw = load_fasta(path)
        elif "dbaasp" in fname.lower():
            raw = load_dbaasp_csv(path)
        elif "camp" in fname.lower():
            raw = load_campr4_csv(path)
        else:
            raw = load_fasta(path)

        # count why sequences are dropped
        n_raw = len(raw)
        n_encoding = n_empty = n_nonstd = n_wrong_length = 0
        kept = []

        for record_id, seq_raw in raw:
            seq = clean_seq(seq_raw)
            if seq is None:
                n_encoding += 1
                continue
            if not seq:
                n_empty += 1
                continue
            if not set(seq) <= set("ACDEFGHIKLMNPQRSTVWY"):
                n_nonstd += 1
                continue
            if not is_valid_seq(seq):
                n_wrong_length += 1
                continue
            kept.append((record_id, seq))

        # remove duplicates inside the database
        seen = set()
        unique = []
        for record_id, seq in kept:
            if seq not in seen:
                seen.add(seq)
                unique.append((record_id, seq))

        records_by_db[db] = unique

        comparison_rows.append({
            "database": db,
            "raw": n_raw,
            "encoding error": n_encoding,
            "empty": n_empty,
            "non-standard aa": n_nonstd,
            "wrong length": n_wrong_length,
            "after filters": len(kept),
            "unique in database": len(unique),
        })
        print(f"{db:16s}: {n_raw:6d} raw -> {len(unique):6d} unique")

    return comparison_rows, records_by_db


def merge_across_databases(records_by_db):
    # one row per sequence, with the databases it comes from
    seq_to_databases = {}
    seq_to_id = {}

    for db, unique in records_by_db.items():
        for record_id, seq in unique:
            if seq not in seq_to_databases:
                seq_to_databases[seq] = set()
                seq_to_id[seq] = f"{db}:{record_id}"
            seq_to_databases[seq].add(db)

    # sequences from apd6 get a flag
    apd6_seqs = {seq for _, seq in records_by_db.get(high_confidence_db, [])}

    rows = []
    for seq, databases in seq_to_databases.items():
        rows.append({
            "seq_id": seq_to_id[seq],
            "sequence": seq,
            "length": len(seq),
            "source_dbs": "|".join(sorted(databases)),
            "N_Sources": len(databases),
            "APD6_verified": 1 if seq in apd6_seqs else 0,
            "label": 1,
        })

    return pd.DataFrame(rows)


def main():
    comparison_rows, records_by_db = load_and_filter()

    # table to compare the databases
    pd.DataFrame(comparison_rows).to_csv(out_dir / "source_comparison.csv", index=False)

    merged = merge_across_databases(records_by_db)
    merged.to_csv(out_dir / "positives_merged.csv", index=False)

    print("\nsummary")
    print(f"unique amp sequences: {len(merged)}")
    print(f"in at least 2 databases: {(merged.N_Sources >= 2).sum()}")
    print(f"APD6_verified: {merged.APD6_verified.sum()}")
    print(f"saved: {out_dir / 'positives_merged.csv'}")
    print(f"saved: {out_dir / 'source_comparison.csv'}")


if __name__ == "__main__":
    main()