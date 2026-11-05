import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from config import out_dir, toxic_hc50_ugml, antifungal_mic_ugml, mic_active_ugml

out_dir.mkdir(parents=True, exist_ok=True)

# fungal genera matched in species names
FUNGAL_GENERA = [
    "candida", "aspergillus", "cryptococcus", "saccharomyces", "batrachochytrium",
    "botrytis", "fusarium", "trichosporon", "neurospora", "penicillium", "rhizopus",
    "mucor", "alternaria", "trichophyton", "microsporum", "epidermophyton", "pichia",
    "malassezia", "colletotrichum", "magnaporthe", "verticillium", "rhizoctonia",
    "kluyveromyces", "cladosporium", "bipolaris", "curvularia", "sporothrix",
    "histoplasma", "coccidioides", "blastomyces", "paracoccidioides", "scedosporium",
    "lichtheimia", "absidia", "trichoderma", "sclerotinia", "ustilago",
    "zygosaccharomyces", "yarrowia", "debaryomyces", "cochliobolus", "gibberella",
    "pyricularia", "monilinia", "exophiala", "fonsecaea", "geotrichum", "rhodotorula",
    "hansenula", "wickerhamomyces", "nakaseomyces", "pneumocystis",
]

# full weight from 20 measurements
FULL_WEIGHT_N = 20

def is_fungal(species):
    if not isinstance(species, str):
        return False
    s = species.lower()
    return any(g in s for g in FUNGAL_GENERA)

def is_human_cell(value):
    # recognize human erythrocyte labels
    s = str(value).strip().lower().replace("erythrocytes", "").strip()
    return s == "human"

def norm_seq(series):
    return series.astype(str).str.upper().str.strip()

def interval_estimate(values, censors):
    # prefer exact values; otherwise estimate from bounds
    values = np.asarray(values, dtype=float)
    censors = np.asarray(censors)
    lower = np.isin(censors, [">", "≥", ">="])
    upper = np.isin(censors, ["<", "≤", "<="])
    exact = ~(lower | upper)

    if exact.any():
        return float(np.median(values[exact]))

    low = values[lower].max() if lower.any() else None
    high = values[upper].min() if upper.any() else None
    if low is not None and high is not None:
        if low < high:
            return float(np.sqrt(low * high))
        # conflicting bounds: use the median
        return float(np.median(values))
    return float(low if low is not None else high)

def aggregate(raw, value_col, censor_col, prefix, use_bounds=False):
    # aggregate values, censoring and weights; drop non-positive values
    df = raw[raw[value_col].notna() & (raw[value_col] > 0)].copy()
    df["_cens"] = df[censor_col].fillna("").astype(str).str.strip() != ""

    g = df.groupby("sequence")

    # use interval estimates when requested
    if use_bounds:
        center = pd.Series({
            seq: interval_estimate(grp[value_col].values,
                                   grp[censor_col].fillna("").astype(str).str.strip().values)
            for seq, grp in g})
    else:
        center = g[value_col].median()

    out = pd.DataFrame({
        f"{prefix}_median": center,
        f"{prefix}_count": g[value_col].count(),
        f"{prefix}_any_censored": g["_cens"].any().astype(int),
    })
    out.index.name = "sequence"
    out[f"{prefix}_log10"] = np.log10(out[f"{prefix}_median"])
    out[f"{prefix}_weight"] = np.minimum(
        1.0, np.log1p(out[f"{prefix}_count"]) / np.log1p(FULL_WEIGHT_N))
    return out.reset_index()

def class_labels(df, value_col, censor_col, threshold, name, inclusive=False):
    # assign labels from exact and censored measurements; ties remain unlabeled
    # inclusive selects < or <= as the positive threshold
    v = df[value_col]
    c = df[censor_col].fillna("").astype(str).str.strip()
    lower = c.isin(["<", "≤", "<="])
    upper = c.isin([">", "≥", ">="])
    exact = ~(lower | upper)

    if inclusive:
        below = (exact | lower) & (v <= threshold)
        # distinguish > from >= at the threshold
        above = (exact & (v > threshold)) | ((c == ">") & (v >= threshold)) | \
                (c.isin(["≥", ">="]) & (v > threshold))
    else:
        below = (exact & (v < threshold)) | (lower & (v <= threshold))
        above = (exact & (v >= threshold)) | (upper & (v >= threshold))

    counts = pd.DataFrame({
        "sequence": df["sequence"], "below": below, "above": above,
    }).groupby("sequence").sum()

    label = pd.Series(np.nan, index=counts.index, name=name)
    label[counts["below"] > counts["above"]] = 1.0
    label[counts["above"] > counts["below"]] = 0.0
    return label.dropna().reset_index()

def strong_amp_labels(mic, limit):
    # positive if any MIC meets the limit; unlabeled if no MIC exists
    valid = mic[mic["mic_ugml"].notna() & (mic["mic_ugml"] > 0)]
    c = valid["mic_censor"].fillna("").astype(str).str.strip()
    good = ~c.isin([">", "≥", ">="]) & (valid["mic_ugml"] <= limit)
    out = good.groupby(valid["sequence"]).any().astype(int).rename("Strong_AMP")
    return out.reset_index()

def load_hc50_raw():
    # combine dbaasp HC50 with missing sequences from hemolytik
    hc = pd.read_csv(out_dir / "hc50_raw.csv")
    hc["sequence"] = norm_seq(hc["sequence"])
    valid = hc["hc50_ugml"].notna() & (hc["hc50_ugml"] > 0)
    dbaasp_seqs = set(hc.loc[valid, "sequence"])

    hem_path = out_dir / "hemolytik2_raw.csv"
    n_hem_added = 0
    if hem_path.exists():
        hem = pd.read_csv(hem_path)
        hem["sequence"] = norm_seq(hem["sequence"])
        hem = hem[~hem["sequence"].isin(dbaasp_seqs)]
        n_hem_added = hem["sequence"].nunique()
        hc = pd.concat([hc, hem[hc.columns.intersection(hem.columns)]], ignore_index=True)

    return hc, len(dbaasp_seqs), n_hem_added

def main():
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    mic = pd.read_csv(out_dir / "mic_raw.csv")
    mic["sequence"] = norm_seq(mic["sequence"])

    # MIC targets for bacteria and fungi
    mic_pos = aggregate(mic[mic.gram_type == "pos"], "mic_ugml", "mic_censor", "MIC_Gram_pos")
    mic_neg = aggregate(mic[mic.gram_type == "neg"], "mic_ugml", "mic_censor", "MIC_Gram_neg")
    mic_fun = aggregate(mic[mic["target_species"].apply(is_fungal)],
                        "mic_ugml", "mic_censor", "MIC_fungal")
    calb_mask = mic["target_species"].astype(str).str.lower().str.contains("candida albicans")
    mic_calb = aggregate(mic[calb_mask], "mic_ugml", "mic_censor", "MIC_Calbicans")

    # HC50 target
    hc, n_dbaasp, n_hem = load_hc50_raw()
    hc50 = aggregate(hc, "hc50_ugml", "hc50_censor", "HC50", use_bounds=True)

    # flag peptides measured only on human cells
    hc["_human"] = hc["target_cell"].apply(is_human_cell)
    valid_hc = hc[hc.hc50_ugml.notna() & (hc.hc50_ugml > 0)]
    human_only = valid_hc.groupby("sequence")["_human"].all().astype(int).rename("HC50_human_only")
    hc50 = hc50.merge(human_only.reset_index(), on="sequence", how="left")

    # human-cell HC50 targets, with bounds and exact values separately
    human_hc = valid_hc[valid_hc["_human"]]
    hc50_human = aggregate(human_hc, "hc50_ugml", "hc50_censor", "HC50_human", use_bounds=True)
    c_human = human_hc["hc50_censor"].fillna("").astype(str).str.strip()
    exact_hc = human_hc[~c_human.isin([">", "≥", ">=", "<", "≤", "<="])]
    hc50_exact = aggregate(exact_hc, "hc50_ugml", "hc50_censor", "HC50_human_exact")[
        ["sequence", "HC50_human_exact_log10", "HC50_human_exact_count"]]

    # strong AMP labels
    strong = strong_amp_labels(mic, mic_active_ugml)

    # classification targets
    toxic = class_labels(valid_hc, "hc50_ugml", "hc50_censor", toxic_hc50_ugml, "Toxic")
    # toxicity labels for human erythrocytes
    toxic_human = class_labels(valid_hc[valid_hc["_human"]], "hc50_ugml", "hc50_censor",
                               toxic_hc50_ugml, "Toxic_human")
    calb_valid = mic[calb_mask & mic.mic_ugml.notna() & (mic.mic_ugml > 0)]
    antifungal = class_labels(calb_valid, "mic_ugml", "mic_censor",
                              antifungal_mic_ugml, "Antifungal_Calbicans", inclusive=True)

    # activity labels for Gram-positive and Gram-negative bacteria
    valid_mic = mic[mic.mic_ugml.notna() & (mic.mic_ugml > 0)]
    active_pos = class_labels(valid_mic[valid_mic.gram_type == "pos"], "mic_ugml", "mic_censor",
                              mic_active_ugml, "Active_Gram_pos", inclusive=True)
    active_neg = class_labels(valid_mic[valid_mic.gram_type == "neg"], "mic_ugml", "mic_censor",
                              mic_active_ugml, "Active_Gram_neg", inclusive=True)
    # activity against any fungus
    fungal_rows = valid_mic[valid_mic["target_species"].apply(is_fungal)]
    active_fungal = class_labels(fungal_rows, "mic_ugml", "mic_censor",
                                 mic_active_ugml, "Active_fungal", inclusive=True)

    # lowest uncensored MIC across organisms
    not_above = ~valid_mic["mic_censor"].fillna("").astype(str).str.strip().isin([">", "≥", ">="])
    best = valid_mic[not_above].groupby("sequence")["mic_ugml"].min()
    best_mic = np.log10(best).rename("MIC_best_log10").reset_index()

    # merge targets into the positive dataset
    targets = pos[["sequence"]].copy()
    for part in (mic_pos, mic_neg, mic_fun, mic_calb, hc50, toxic, toxic_human, antifungal,
                 active_pos, active_neg, active_fungal, best_mic, strong, hc50_human, hc50_exact):
        targets = targets.merge(part, on="sequence", how="left")

    # selectivity indices
    targets["SI_pos_log10"] = targets["HC50_log10"] - targets["MIC_Gram_pos_log10"]
    targets["SI_neg_log10"] = targets["HC50_log10"] - targets["MIC_Gram_neg_log10"]

    targets.to_csv(out_dir / "targets_table.csv", index=False)

    print("labels for the positives (from positives_filtered.csv)")
    print(f"positives: {len(targets)}")
    for name in ["MIC_Gram_pos", "MIC_Gram_neg", "MIC_fungal", "MIC_Calbicans", "HC50"]:
        n = targets[f"{name}_median"].notna().sum()
        cens = targets[f"{name}_any_censored"].sum()
        w1 = (targets[f"{name}_count"] == 1).sum()
        print(f"{name:14s}: {n:6d} with label, {int(cens):5d} with a censored measurement, "
              f"{int(w1):5d} with one measurement")

    n_hc = targets["HC50_median"].notna().sum()
    n_h = int((targets["HC50_human_only"] == 1).sum())
    print(f"\nhc50 from dbaasp (all sequences in the file): {n_dbaasp}")
    print(f"hc50 added from hemolytik:                    {n_hem}")
    print(f"HC50_human_only = 1: {n_h} of {n_hc}")
    print(f"SI_pos computed: {targets.SI_pos_log10.notna().sum()}")
    print(f"SI_neg computed: {targets.SI_neg_log10.notna().sum()}")

    print(f"\nclassification labels (HC50 < {toxic_hc50_ugml:g} ug/ml = toxic, "
          f"MIC <= {antifungal_mic_ugml:g} ug/ml = active against C. albicans)")
    for col, one, zero in [("Toxic", "toxic", "non-toxic"),
                           ("Toxic_human", "toxic", "non-toxic"),
                           ("Antifungal_Calbicans", "active", "inactive"),
                           ("Active_Gram_pos", "active", "inactive"),
                           ("Active_Gram_neg", "active", "inactive"),
                           ("Active_fungal", "active", "inactive")]:
        n1 = int((targets[col] == 1).sum())
        n0 = int((targets[col] == 0).sum())
        unk = int(targets[col].isna().sum())
        print(f"{col:21s}: {n1:5d} {one}, {n0:5d} {zero}, {unk:5d} without label")
    n_hc_unlabeled = int((targets["HC50_median"].notna() & targets["Toxic"].isna()).sum())
    print(f"with hc50 but without a Toxic label (no deciding measurement): {n_hc_unlabeled}")

    print(f"best MIC as a number: {int(targets['MIC_best_log10'].notna().sum())} peptides")
    n_strong = int((targets["Strong_AMP"] == 1).sum())
    n_weak = int((targets["Strong_AMP"] == 0).sum())
    n_no_mic = int(targets["Strong_AMP"].isna().sum())
    print(f"\nstrong amps (MIC <= {mic_active_ugml:g} ug/ml against any organism): {n_strong}")
    print(f"with a MIC but none that low: {n_weak}, without a MIC: {n_no_mic}")
    n_hum = int(targets["HC50_human_median"].notna().sum())
    n_hum_exact = int(targets["HC50_human_exact_log10"].notna().sum())
    print(f"hc50 on human erythrocytes: {n_hum} peptides, {n_hum_exact} with an exact value")
    print(f"\nsaved: {out_dir / 'targets_table.csv'}")

if __name__ == "__main__":
    main()