import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from config import out_dir, random_seed
from utils import molecular_weight


def main():
    # load the raw mic data
    mic_raw = pd.read_csv(out_dir / "mic_raw.csv")

    # take only rows where the unit was µM (that is where the conversion happens)
    mic_um = mic_raw[mic_raw["unit_original"] == "µM"].dropna(subset=["mic_ugml"])

    # 10 random examples
    samples = mic_um.sample(n=min(10, len(mic_um)), random_state=random_seed)

    print("=" * 80)
    print("EXAMPLES OF THE CONVERSION µM -> µg/ml FOR MANUAL CHECK")
    print("=" * 80)
    print()
    print("Source of the formula:")
    print("  Standard conversion between molar and mass concentration used in biochemistry.")
    print("  Formula: µg/ml = µM × MW [Da] / 1000")
    print("  Reference: Stryer L, Berg JM, Tymoczko JL (2002) Biochemistry, 5th ed.")
    print("  W.H. Freeman and Company, New York. ISBN: 0-7167-4684-0")
    print("  Chapter 2: Biochemical Evolution.")
    print()
    print("-" * 80)

    # recalculate every example by hand and compare with the result from the code
    rows = []
    for _, row in samples.iterrows():
        seq = row["sequence"]
        mw = molecular_weight(seq)
        mic_um_val = row["mic_value_original"]
        mic_ugml_calc = mic_um_val * mw / 1000
        mic_ugml_code = row["mic_ugml"]

        rows.append({
            "sequence (first 20 aa)": seq[:20] + "...",
            "MIC [µM]": round(mic_um_val, 4),
            "molecular weight [Da]": round(mw, 2),
            "calculated µg/ml": round(mic_ugml_calc, 4),
            "code result µg/ml": round(mic_ugml_code, 4),
            "match": "OK" if abs(mic_ugml_calc - mic_ugml_code) < 0.01 else "ERROR",
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print()
    print("-" * 80)
    print(f"checked {len(rows)} random examples")
    print(f"all match: {(df['match'] == 'OK').all()}")

    # add the source of the formula to the csv
    source_info = pd.DataFrame([
        {"sequence (first 20 aa)": "Conversion formula: µg/ml = µM × MW [Da] / 1000"},
        {"sequence (first 20 aa)": "Reference: Stryer L, Berg JM, Tymoczko JL (2002) Biochemistry, 5th ed."},
        {"sequence (first 20 aa)": "W.H. Freeman and Company, New York. ISBN: 0-7167-4684-0"},
    ])

    df_full = pd.concat([df, source_info], ignore_index=True)
    df_full.to_csv(out_dir / "conversion_audit.csv", index=False)
    print(f"saved: {out_dir / 'conversion_audit.csv'}")


if __name__ == "__main__":
    main()