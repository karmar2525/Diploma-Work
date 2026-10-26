import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from config import out_dir, random_seed

# prints the raw measurements behind a few labels, so they can be checked by hand
# not a part of the pipeline, run it when you want to spot-check the data

n_examples = 3


def norm(series):
    return series.astype(str).str.upper().str.strip()


def show_hc50(master, hc50_raw, title, mask):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    for _, row in master[mask].sample(n=n_examples, random_state=random_seed).iterrows():
        print(f"\n{row['ID_Peptide']}  ({row['length']} aa)  {row['sequence']}")
        print(f"label Toxic = {row['Toxic']:.0f}, HC50 estimate = {row['HC50_median']:.1f} ug/ml, "
              f"{row['HC50_count']:.0f} measurements, any censored = {row['HC50_any_censored']:.0f}")
        rows = hc50_raw[hc50_raw["sequence"] == row["sequence"]]
        print(rows[["hc50_value_original", "unit_original", "hc50_ugml", "hc50_censor",
                    "target_cell", "source"]].to_string(index=False))


def show_candida(master, mic_raw, title, mask):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    for _, row in master[mask].sample(n=n_examples, random_state=random_seed).iterrows():
        print(f"\n{row['ID_Peptide']}  ({row['length']} aa)  {row['sequence']}")
        print(f"label Antifungal_Calbicans = {row['Antifungal_Calbicans']:.0f}, "
              f"MIC median = {row['MIC_Calbicans_median']:.1f} ug/ml, "
              f"{row['MIC_Calbicans_count']:.0f} measurements")
        rows = mic_raw[(mic_raw["sequence"] == row["sequence"])
                       & mic_raw["target_species"].astype(str).str.lower()
                       .str.contains("candida albicans")]
        print(rows[["mic_value_original", "unit_original", "mic_ugml", "mic_censor",
                    "target_species"]].to_string(index=False))


def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = master[master["label"] == 1]

    # hc50 from dbaasp, and from hemolytik only for sequences that dbaasp does not have (as in 09)
    dbaasp = pd.read_csv(out_dir / "hc50_raw.csv")
    dbaasp["sequence"] = norm(dbaasp["sequence"])
    hemolytik = pd.read_csv(out_dir / "hemolytik2_raw.csv")
    hemolytik["sequence"] = norm(hemolytik["sequence"])
    hemolytik = hemolytik[~hemolytik["sequence"].isin(set(dbaasp["sequence"]))]
    hc50_raw = pd.concat([dbaasp, hemolytik], ignore_index=True)
    mic_raw = pd.read_csv(out_dir / "mic_raw.csv")
    mic_raw["sequence"] = norm(mic_raw["sequence"])

    show_hc50(master, hc50_raw, "TOXIC (HC50 below the threshold)", master["Toxic"] == 1)
    show_hc50(master, hc50_raw, "NOT TOXIC (HC50 above the threshold)", master["Toxic"] == 0)
    show_candida(master, mic_raw, "ACTIVE against C. albicans", master["Antifungal_Calbicans"] == 1)
    show_candida(master, mic_raw, "NOT ACTIVE against C. albicans", master["Antifungal_Calbicans"] == 0)

    print("\nthresholds: see toxic_hc50_ugml and antifungal_mic_ugml in config.py")


if __name__ == "__main__":
    main()