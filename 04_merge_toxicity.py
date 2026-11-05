# merges the HC50 of DBAASP and Hemolytik into one table
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from config import out_dir

out_dir.mkdir(parents=True, exist_ok=True)

def main():
    # load hc50 from dbaasp and from hemolytik
    dbaasp = pd.read_csv(out_dir / "hc50_aggregated.csv").rename(
        columns={"Peptide Sequence": "sequence"})
    dbaasp["source"] = "DBAASP"

    hemolytik = pd.read_csv(out_dir / "hemolytik2_labels.csv")

    # from hemolytik take only sequences that are not in dbaasp
    hemolytik_new = hemolytik[~hemolytik.sequence.isin(dbaasp.sequence)]

    # join both tables
    cols = ["sequence", "HC50_median", "HC50_min", "HC50_max",
            "HC50_count", "HC50_any_censored", "source"]
    merged = pd.concat([dbaasp[cols], hemolytik_new[cols]], ignore_index=True)
    merged = merged.drop_duplicates("sequence", keep="first")

    merged.to_csv(out_dir / "hc50_merged.csv", index=False)

    print("merged hc50 tables")
    print(f"sequences in total: {len(merged)}")
    print(f"from dbaasp:        {int((merged.source == 'DBAASP').sum())}")
    print(f"from hemolytik 2.0: {int((merged.source == 'Hemolytik2').sum())}")
    print(f"saved: {out_dir / 'hc50_merged.csv'}")


if __name__ == "__main__":
    main()