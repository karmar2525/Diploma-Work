# reads the MIC and HC50 measurements of DBAASP
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

from config import data_dir, out_dir, dbaasp_mic_file, dbaasp_hc50_file
from utils import parse_concentration, convert_to_ugml

out_dir.mkdir(parents=True, exist_ok=True)

GRAM_POS = ["staphylococcus", "streptococcus", "bacillus", "enterococcus",
            "listeria", "clostridium", "corynebacterium", "mycobacterium",
            "lactobacillus", "micrococcus"]

GRAM_NEG = ["escherichia", "pseudomonas", "klebsiella", "salmonella",
            "acinetobacter", "haemophilus", "enterobacter", "proteus",
            "serratia", "shigella", "helicobacter", "vibrio",
            "burkholderia", "moraxella"]


def classify_gram(species):
    # check the species name against the lists of genera
    if not isinstance(species, str):
        return None
    species_lower = species.lower()
    for g in GRAM_POS:
        if g in species_lower:
            return "pos"
    for g in GRAM_NEG:
        if g in species_lower:
            return "neg"
    return None


def summarize(values, prefix):
    # median, min, max and count, nan if there are no measurements
    n = len(values)
    return {
        f"{prefix}_median": values.median() if n > 0 else np.nan,
        f"{prefix}_min": values.min() if n > 0 else np.nan,
        f"{prefix}_max": values.max() if n > 0 else np.nan,
        f"{prefix}_count": n if n > 0 else np.nan,
    }


def build_mic_raw():
    mic = pd.read_csv(data_dir / dbaasp_mic_file)

    # take only the MIC measurements
    mic_clean = mic[mic["Activity Measure"] == "MIC"].copy()

    # split the value and the < or > sign
    mic_clean[["mic_value", "mic_censor"]] = mic_clean["Activity"].apply(
        lambda x: pd.Series(parse_concentration(x)))

    # convert everything to ug/ml
    mic_clean["mic_ugml"] = mic_clean.apply(
        lambda r: convert_to_ugml(r["mic_value"], r["Unit"], r["Peptide Sequence"]), axis=1)

    # gram type from the species name
    mic_clean["gram_type"] = mic_clean["Target Species"].apply(classify_gram)

    raw = mic_clean[["Peptide Sequence", "mic_value", "Unit", "mic_ugml",
                     "mic_censor", "Target Species", "gram_type"]].copy()
    raw.columns = ["sequence", "mic_value_original", "unit_original",
                   "mic_ugml", "mic_censor", "target_species", "gram_type"]

    # add the source column
    raw["source"] = "DBAASP"

    raw.to_csv(out_dir / "mic_raw.csv", index=False)
    print(f"mic raw: {len(raw)} measurements")
    print(f"gram+: {(raw.gram_type == 'pos').sum()}")
    print(f"gram-: {(raw.gram_type == 'neg').sum()}")
    print(f"unknown: {raw.gram_type.isna().sum()}")
    return raw


def build_mic_aggregated(raw):
    # one row per sequence
    result = []

    for seq, group in raw.groupby("sequence"):
        row = {"sequence": seq}
        row.update(summarize(group[group.gram_type == "pos"]["mic_ugml"].dropna(), "MIC_Gram_pos"))
        row.update(summarize(group[group.gram_type == "neg"]["mic_ugml"].dropna(), "MIC_Gram_neg"))
        row.update(summarize(group["mic_ugml"].dropna(), "MIC_total"))
        result.append(row)

    mic_agg = pd.DataFrame(result)
    mic_agg.to_csv(out_dir / "mic_aggregated.csv", index=False)
    print(f"\nmic aggregated: {len(mic_agg)} unique sequences")
    print(f"with MIC gram+: {mic_agg.MIC_Gram_pos_count.notna().sum()}")
    print(f"with MIC gram-: {mic_agg.MIC_Gram_neg_count.notna().sum()}")
    return mic_agg


def build_hc50_raw():
    hc = pd.read_csv(data_dir / dbaasp_hc50_file)

    # take only erythrocytes and rows with 50% hemolysis
    is_erythrocyte = hc["Target Cell"].str.contains("erythrocyte", case=False, na=False)
    is_50_percent = (hc["Activity Measure for Lysis"].astype(str)
                     .str.contains(r"\b50%\s*Hemolysis", case=False, na=False)
                     | hc["Activity Measure for Lysis"].astype(str).str.strip().eq("HC50"))

    hc50 = hc[is_erythrocyte & is_50_percent].copy()

    # value and < or > sign, then ug/ml (same as for mic)
    hc50[["hc50_value", "hc50_censor"]] = hc50["Peptide Concentration"].apply(
        lambda x: pd.Series(parse_concentration(x)))

    hc50["hc50_ugml"] = hc50.apply(
        lambda r: convert_to_ugml(r["hc50_value"], r["Unit"], r["Peptide Sequence"]), axis=1)

    raw = hc50[["Peptide Sequence", "hc50_value", "Unit", "hc50_ugml",
                "hc50_censor", "Target Cell"]].copy()
    raw.columns = ["sequence", "hc50_value_original", "unit_original",
                   "hc50_ugml", "hc50_censor", "target_cell"]
    raw["source"] = "DBAASP"

    raw.to_csv(out_dir / "hc50_raw.csv", index=False)
    print(f"\nhc50 raw: {len(raw)} measurements")
    return raw


def build_hc50_aggregated(raw):
    # one row per sequence
    result = []

    for seq, group in raw.groupby("sequence"):
        vals = group["hc50_ugml"].dropna()
        if len(vals) == 0:
            continue
        result.append({
            "sequence": seq,
            "HC50_median": vals.median(),
            "HC50_min": vals.min(),
            "HC50_max": vals.max(),
            "HC50_count": len(vals),
            "HC50_any_censored": (group["hc50_censor"] != "").any(),
        })

    hc50_agg = pd.DataFrame(result)
    hc50_agg.to_csv(out_dir / "hc50_aggregated.csv", index=False)
    print(f"hc50 aggregated: {len(hc50_agg)} unique sequences")
    return hc50_agg


def main():
    mic_raw = build_mic_raw()
    build_mic_aggregated(mic_raw)
    hc50_raw = build_hc50_raw()
    build_hc50_aggregated(hc50_raw)
    print("\nsaved: mic_raw.csv, mic_aggregated.csv, hc50_raw.csv, hc50_aggregated.csv")


if __name__ == "__main__":
    main()