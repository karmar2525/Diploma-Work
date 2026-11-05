import re
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from config import standard_aa, len_min, len_max

def clean_seq(seqobj):
    # uppercase and remove gaps and stop symbols
    # return None if decoding fails
    try:
        s = str(seqobj)
    except UnicodeDecodeError:
        return None
    return s.upper().replace("-", "").replace("*", "").strip()

def is_valid_seq(seq):
    # check length and amino acid characters
    if not seq:
        return False
    if not set(seq) <= standard_aa:
        return False
    return len_min <= len(seq) <= len_max

def molecular_weight(seq):
    # molecular weight in Da; nan if unavailable
    try:
        s = "".join(c for c in str(seq).upper() if c in standard_aa)
        return ProteinAnalysis(s).molecular_weight() if s else np.nan
    except Exception:
        return np.nan

def convert_to_ugml(value, unit, seq):
    # convert concentration to ug/ml
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    unit_clean = str(unit).lower().replace("μ", "µ")
    mw = molecular_weight(seq)

    # molar units require molecular weight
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
    # extract the numeric value and censoring sign
    # e.g. '>200' -> (200.0, '>'), '16' -> (16.0, '')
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
    # same length and at most one difference
    diff = 0
    for x, y in zip(a, b):
        if x != y:
            diff += 1
            if diff > 1:
                return False
    return True

def length_bin(n):
    # length groups for reports
    if n <= 10:
        return "<=10"
    if n <= 20:
        return "11-20"
    if n <= 30:
        return "21-30"
    if n <= 50:
        return "31-50"
    return "51-100"

# amino acids in fixed order
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# feature sets for baseline models
FEATURE_SETS = {
    "length only": ["length"],
    "3 physchem": ["charge_net", "gravy", "frac_KR"],
    "composition": [f"frac_{a}" for a in AMINO_ACIDS],
    "composition + length + 3 physchem": (
        [f"frac_{a}" for a in AMINO_ACIDS] + ["length", "charge_net", "gravy", "frac_KR"]),
}

def add_composition(df):
    # calculate each amino acid fraction
    for a in AMINO_ACIDS:
        df[f"frac_{a}"] = df["sequence"].str.count(a) / df["length"]
    return df

def load_embeddings(path):
    # load ESM-2 embeddings, one row per peptide
    import pandas as pd

    # ids may be stored as python objects
    data = np.load(path, allow_pickle=True)
    emb = pd.DataFrame(data["embeddings"],
                       columns=[f"emb_{i}" for i in range(data["embeddings"].shape[1])])
    emb["ID_Peptide"] = [str(i) for i in data["ids"]]
    return emb

def plot_length_distribution(amp_lengths, non_amp_lengths, title, path):
    # compare AMP and non-AMP length distributions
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
    # bins: individual lengths up to 40 aa, then groups of 5 aa
    n = int(n)
    if n <= 40:
        return n
    return 40 + 5 * ((n - 41) // 5 + 1)

def match_negatives_by_length(negatives, pos_lengths, ratios, seed):
    # sample negatives per length bin; smaller ratios are subsets of larger ones
    # return selected row labels for each ratio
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

def make_aligner():
    # global alignment with BLOSUM45 and gap scores -5/-1
    from Bio import Align
    from Bio.Align import substitution_matrices
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM45")
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1
    return aligner

def sequence_identity(aligner, a, b):
    # identical aligned positions divided by alignment length, including gaps
    alignment = aligner.align(a, b)[0]
    blocks_a, blocks_b = alignment.aligned
    same = 0
    columns = 0
    for (a0, a1), (b0, b1) in zip(blocks_a, blocks_b):
        columns += a1 - a0
        same += sum(x == y for x, y in zip(a[a0:a1], b[b0:b1]))
    return same / (len(a) + len(b) - columns)

def match_negatives_by_properties(negatives, positives, columns):
    # match same-length peptides by the closest standardized feature values
    # assign negatives within each length bin; do not reuse a negative
    # return selected negative row labels and unmatched positive count
    import pandas as pd
    from scipy.optimize import linear_sum_assignment

    pool = negatives.dropna(subset=columns)
    pos = positives.dropna(subset=columns)
    scale = pd.concat([pool[columns], pos[columns]]).std().replace(0, 1).values

    pool_bins = pool["length"].apply(length_match_bin).to_numpy()
    pos_bins = pos["length"].apply(length_match_bin).to_numpy()
    pool_values = pool[columns].values / scale
    pos_values = pos[columns].values / scale

    chosen = []
    missing = 0
    for b in sorted(set(pos_bins)):
        p_idx = np.where(pos_bins == b)[0]
        n_idx = np.where(pool_bins == b)[0]
        if len(n_idx) == 0:
            missing += len(p_idx)
            continue
        diff = pos_values[p_idx][:, None, :] - pool_values[n_idx][None, :, :]
        cost = np.sqrt((diff ** 2).sum(axis=2))
        rows, cols = linear_sum_assignment(cost)
        chosen.extend(pool.index[n_idx[cols]])
        missing += len(p_idx) - len(rows)
    return chosen, missing