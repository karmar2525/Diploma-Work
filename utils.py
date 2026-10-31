import re
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from config import standard_aa, len_min, len_max


def clean_seq(seqobj):
    # make it uppercase and remove dashes and stars
    # if biopython cannot decode a character return None
    try:
        s = str(seqobj)
    except UnicodeDecodeError:
        return None
    return s.upper().replace("-", "").replace("*", "").strip()


def is_valid_seq(seq):
    # check if the sequence has a good length and only standard amino acids
    if not seq:
        return False
    if not set(seq) <= standard_aa:
        return False
    return len_min <= len(seq) <= len_max


def molecular_weight(seq):
    # molecular weight in Da, nan if it cannot be computed
    try:
        s = "".join(c for c in str(seq).upper() if c in standard_aa)
        return ProteinAnalysis(s).molecular_weight() if s else np.nan
    except Exception:
        return np.nan


def convert_to_ugml(value, unit, seq):
    # convert the concentration to ug/ml
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    unit_clean = str(unit).lower().replace("μ", "µ")
    mw = molecular_weight(seq)

    # uM, nM and mM need the molecular weight
    if unit_clean in ("µg/ml", "ug/ml"):
        return value
    if unit_clean == "mg/ml":
        return value * 1000
    if unit_clean in ("µm", "um"):
        if mw and not np.isnan(mw):
            return value * mw / 1000
        return np.nan
    if unit_clean == "nm":
        if mw and not np.isnan(mw):
            return value * mw / 1e6
        return np.nan
    if unit_clean == "mm":
        if mw and not np.isnan(mw):
            return value * mw
        return np.nan
    return np.nan


def parse_concentration(x):
    # take the number and the < or > sign from the text
    # e.g. '>200' gives (200.0, '>'), '16' gives (16.0, '')
    s = str(x).strip()
    censor = ""

    m = re.match(r"^\s*([<>≤≥]=?)\s*", s)
    if m:
        censor = m.group(1)
        s = s[m.end():]

    s = s.replace(",", ".")
    numbers = re.findall(r"[\d.]+", s)

    if not numbers:
        return np.nan, censor
    return float(numbers[0]), censor


def hamming_le1(a, b):
    # same length, true if they differ at one position at most
    diff = 0
    for x, y in zip(a, b):
        if x != y:
            diff += 1
            if diff > 1:
                return False
    return True


def length_bin(n):
    # length groups used in the reports
    if n <= 10:
        return "<=10"
    if n <= 20:
        return "11-20"
    if n <= 30:
        return "21-30"
    if n <= 50:
        return "31-50"
    return "51-100"


# amino acids in a fixed order, used for the composition features
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# sets of features compared by the baseline models
FEATURE_SETS = {
    "length only": ["length"],
    "3 physchem": ["charge_net", "gravy", "frac_KR"],
    "composition": [f"frac_{a}" for a in AMINO_ACIDS],
    "composition + length + 3 physchem": (
        [f"frac_{a}" for a in AMINO_ACIDS] + ["length", "charge_net", "gravy", "frac_KR"]),
}


def add_composition(df):
    # fraction of every amino acid in the sequence
    for a in AMINO_ACIDS:
        df[f"frac_{a}"] = df["sequence"].str.count(a) / df["length"]
    return df


def load_embeddings(path):
    # embeddings made by 14_embed_esm2.py, one row per peptide
    import pandas as pd

    # allow_pickle because the ids may be saved as python objects, the file is made by 14
    data = np.load(path, allow_pickle=True)
    emb = pd.DataFrame(data["embeddings"],
                       columns=[f"emb_{i}" for i in range(data["embeddings"].shape[1])])
    emb["ID_Peptide"] = [str(i) for i in data["ids"]]
    return emb


def plot_length_distribution(amp_lengths, non_amp_lengths, title, path):
    # histogram of lengths, amp vs non-amp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = list(range(0, 105, 5))
    plt.figure(figsize=(8, 5))
    plt.hist(amp_lengths, bins=bins, density=True, alpha=0.6,
             color="#4c78b8", label="AMP (label 1)")
    plt.hist(non_amp_lengths, bins=bins, density=True, alpha=0.6,
             color="#e377a8", label="non-AMP (label 0)")
    plt.xlabel("Sequence length [aa]")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def length_match_bin(n):
    # one bin per length up to 40 aa, then bins of 5 aa, used to match the lengths of two sets
    n = int(n)
    if n <= 40:
        return n
    return 40 + 5 * ((n - 41) // 5 + 1)


def match_negatives_by_length(negatives, pos_lengths, ratios, seed):
    # for every length bin take (ratio x number of positives in the bin) negatives
    # the negatives of a smaller ratio are always a part of those of a larger ratio
    # returns {ratio: list of the row labels of the chosen negatives}
    rng = np.random.RandomState(seed)
    pos_bins = pos_lengths.apply(length_match_bin).value_counts().sort_index()
    neg_bins = negatives["length"].apply(length_match_bin).to_numpy()

    order = {}
    for b in pos_bins.index:
        rows = np.array(negatives.index[neg_bins == b])
        rng.shuffle(rows)
        order[b] = rows

    chosen = {}
    for r in ratios:
        picked, missing = [], 0
        for b, n_pos in pos_bins.items():
            want = int(round(r * n_pos))
            picked.extend(order[b][:want])
            missing += max(0, want - len(order[b]))
        chosen[r] = picked
        text = f"ratio 1:{r:g}: {len(picked)} negatives for {int(pos_bins.sum())} positives"
        if missing:
            text += f", {missing} missing in the length bins"
        print(text)
    return chosen