import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re
import numpy as np
import pandas as pd

from config import data_dir, out_dir
from utils import clean_seq, is_valid_seq, convert_to_ugml

out_dir.mkdir(parents=True, exist_ok=True)

hemolytik_file = "Hemolytik2_complete_data.csv"

# pieces of the patterns: unit, number and a < or > sign
UNIT = r"(µM|μM|uM|µg/ml|μg/ml|ug/ml|mg/ml|mg/l|nM|mM)"
NUM = r"(\d+(?:\.\d+)?)"
OP = r"([<>≤≥~]?)"

# e.g. "LC50 = 1.4±0.2 µM", "LC50 >200 µM", "IC50 >>100 µM"
# IC50 and LD50 are treated like LC50 because here they describe lysis of erythrocytes
RE_LC50 = re.compile(
    rf"^\s*(?:LC50|HC50|EC50|IC50|LD50)\s*(=|[<>≤≥~]{{1,2}}=?)?\s*{NUM}(?:\s*±\s*[\d.]+)?\s*{UNIT}",
    re.IGNORECASE)

# e.g. "0 % Hemolysis at 100 µM", "50 % Hemolysis at >10 µM (pH 7.4)", "<8 % Hemolysis at 150 µM",
# "0-3% Hemolysis at 80 µg/ml", "0 ± 0 % Hemolysis at 256 µg/ml", "0.01 fractions Hemolysis at 0.5 µM"
RE_PCT = re.compile(
    rf"^\s*{OP}\s*{NUM}(?:\s*[-–]\s*{NUM})?(?:\s*±\s*[\d.]+)?\s*(%|fractions?)\s*hemoly\w*"
    rf"\s*(?:at|@)\s*{OP}\s*{NUM}(?:\s*±\s*[\d.]+)?\s*{UNIT}",
    re.IGNORECASE)

# e.g. "No Hemolysis at 10 µM (non-hemolytic)"
RE_NONE = re.compile(
    rf"^\s*no\s+hemoly\w*\s*(?:at|@)\s*{OP}\s*{NUM}\s*{UNIT}",
    re.IGNORECASE)

# these are skipped - MHC is the minimal hemolytic concentration, not HC50
# the rest is qualitative or not about hemolysis
RE_SKIP = re.compile(
    r"^\s*(MHC\b|zone of inhibition|low hemoly|moderate hemoly|high hemoly)",
    re.IGNORECASE)

# no number in these so there is no HC50 to take
NO_NUMBER = {"hemolytic", "non-hemolytic", "non hemolytic", "nonhemolytic"}

CENSOR_MAP = {"=": "", "~": "", ">=": "≥", "<=": "≤", ">>": ">", "<<": "<"}


def norm_unit(unit):
    # mg/L is the same as ug/ml
    return "µg/ml" if unit.lower() == "mg/l" else unit


def pct_to_censor(pct_op, pct, conc_op):
    # from the percent of hemolysis at a concentration decide what we know about HC50
    # "" = exact value, ">" = HC50 above the concentration, "<" = HC50 below it
    # None = unclear entry, skip it
    if conc_op in (">", "≥"):
        return conc_op if pct <= 50 else None
    if conc_op in ("<", "≤"):
        return conc_op if pct >= 50 else None
    if pct_op in ("<", "≤"):
        return ">" if pct <= 50 else None
    if pct_op in (">", "≥"):
        return "<" if pct >= 50 else None
    if pct == 50:
        return ""
    return ">" if pct < 50 else "<"


def parse_activity(text):
    # returns (value, unit, censor) or None
    if not isinstance(text, str):
        return None
    text = text.strip()

    # LC50 style entries
    m = RE_LC50.search(text)
    if m:
        op = CENSOR_MAP.get(m.group(1) or "", m.group(1) or "")
        return float(m.group(2)), norm_unit(m.group(3)), op

    # "no hemolysis at ..." is 0%
    m = RE_NONE.search(text)
    if m:
        conc_op, conc, unit = m.groups()
        censor = pct_to_censor("", 0.0, conc_op)
        if censor is None:
            return None
        return float(conc), norm_unit(unit), censor

    # percent of hemolysis at a concentration
    m = RE_PCT.search(text)
    if m:
        pct_op, lo, hi, kind, conc_op, conc, unit = m.groups()
        lo = float(lo)
        hi = float(hi) if hi is not None else None
        if kind.lower().startswith("fraction"):
            lo = lo * 100
            hi = hi * 100 if hi is not None else None
        # for a range take the end that is on the right side of 50%
        if hi is None:
            pct = lo
        elif hi < 50:
            pct = hi
        elif lo > 50:
            pct = lo
        else:
            return None
        censor = pct_to_censor(pct_op, pct, conc_op)
        if censor is None:
            return None
        return float(conc), norm_unit(unit), censor

    return None


def main():
    path = data_dir / hemolytik_file
    label_cols = ["sequence", "HC50_median", "HC50_min", "HC50_max",
                  "HC50_count", "HC50_any_censored", "source"]
    raw_cols = ["sequence", "hc50_value_original", "unit_original", "hc50_ugml",
                "hc50_censor", "target_cell", "source"]

    if not path.exists():
        print(f"file missing {path}, skipping hemolytik")
        pd.DataFrame(columns=label_cols).to_csv(out_dir / "hemolytik2_labels.csv", index=False)
        pd.DataFrame(columns=raw_cols).to_csv(out_dir / "hemolytik2_raw.csv", index=False)
        return

    df = pd.read_csv(path)
    print(f"loaded {len(df)} records from hemolytik 2.0")

    # natural amino acids only
    df = df[df["non_nat"].isna()].copy()
    print(f"after natural aa filter: {len(df)}")

    # clean the sequences and check the length
    df["sequence"] = df["seq"].apply(lambda x: clean_seq(x) if isinstance(x, str) else None)
    df = df.dropna(subset=["sequence"])
    df = df[df["sequence"].apply(is_valid_seq)]
    print(f"after length filter: {len(df)}")

    # read value, unit and sign from the activity text
    parsed = df["activity"].apply(parse_activity)
    df["value"] = parsed.apply(lambda p: p[0] if p else np.nan)
    df["unit"] = parsed.apply(lambda p: p[1] if p else None)
    df["hc50_censor"] = parsed.apply(lambda p: p[2] if p else "")

    # check what was left out
    act = df["activity"].fillna("").astype(str).str.strip()
    no_number = act.str.lower().isin(NO_NUMBER)
    skipped = act.apply(lambda a: bool(RE_SKIP.search(a)))
    unparsed = df[df["value"].isna() & ~no_number & ~skipped]

    print(f"\nno number (Hemolytic / Non-hemolytic): {int(no_number.sum())}")
    print(f"skipped (MHC, qualitative): {int(skipped.sum())}")
    print(f"not parsed: {len(unparsed)}")
    if len(unparsed) > 0:
        counts = unparsed["activity"].value_counts()
        counts.rename_axis("activity").reset_index(name="count").to_csv(
            out_dir / "hemolytik2_unparsed.csv", index=False)
        print("most common not parsed (full list in hemolytik2_unparsed.csv):")
        print(counts.head(40).to_string())

    # convert to ug/ml and drop values <= 0
    df = df.dropna(subset=["value"]).copy()
    df["hc50_ugml"] = df.apply(
        lambda r: convert_to_ugml(r["value"], r["unit"], r["sequence"]), axis=1)
    df = df[df["hc50_ugml"].notna() & (df["hc50_ugml"] > 0)].copy()

    # one row per measurement, same columns as hc50_raw from dbaasp
    raw = pd.DataFrame({
        "sequence": df["sequence"],
        "hc50_value_original": df["value"],
        "unit_original": df["unit"],
        "hc50_ugml": df["hc50_ugml"],
        "hc50_censor": df["hc50_censor"],
        "target_cell": df["source"],
        "source": "Hemolytik2",
    })
    raw.to_csv(out_dir / "hemolytik2_raw.csv", index=False)

    # aggregation per sequence
    result = []
    for seq, group in raw.groupby("sequence"):
        vals = group["hc50_ugml"]
        result.append({
            "sequence": seq,
            "HC50_median": vals.median(),
            "HC50_min": vals.min(),
            "HC50_max": vals.max(),
            "HC50_count": len(vals),
            "HC50_any_censored": bool((group["hc50_censor"].fillna("") != "").any()),
            "source": "Hemolytik2",
        })

    result_df = pd.DataFrame(result, columns=label_cols)
    result_df.to_csv(out_dir / "hemolytik2_labels.csv", index=False)

    print(f"\nhc50 measurements: {len(raw)}")
    print(f"censored: {int((raw.hc50_censor.fillna('') != '').sum())}")
    print(f"sequences with hc50: {len(result_df)}")
    print("\nerythrocyte species (source column):")
    print(raw["target_cell"].value_counts(dropna=False).head(15).to_string())
    print(f"\nsaved: {out_dir / 'hemolytik2_raw.csv'}")
    print(f"saved: {out_dir / 'hemolytik2_labels.csv'}")


if __name__ == "__main__":
    main()