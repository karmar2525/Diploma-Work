import multiprocessing
import re
import time

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from config import standard_aa, len_min, len_max


def clean_seq(seqobj):
    try:
        s = str(seqobj)
    except UnicodeDecodeError:
        return None
    return s.upper().replace("-", "").replace("*", "").strip()


def is_valid_seq(seq):
    if not seq:
        return False
    if not set(seq) <= standard_aa:
        return False
    return len_min <= len(seq) <= len_max


def molecular_weight(seq):
    try:
        s = "".join(c for c in str(seq).upper() if c in standard_aa)
        return ProteinAnalysis(s).molecular_weight() if s else np.nan
    except Exception:
        return np.nan


def convert_to_ugml(value, unit, seq):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    unit_clean = str(unit).lower().replace("μ", "µ")
    mw = molecular_weight(seq)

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
    diff = 0
    for x, y in zip(a, b):
        if x != y:
            diff += 1
            if diff > 1:
                return False
    return True


def length_bin(n):
    if n <= 10:
        return "<=10"
    if n <= 20:
        return "11-20"
    if n <= 30:
        return "21-30"
    if n <= 50:
        return "31-50"
    return "51-100"


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

FEATURE_SETS = {
    "length only": ["length"],
    "3 physchem": ["charge_net", "gravy", "frac_KR"],
    "composition": [f"frac_{a}" for a in AMINO_ACIDS],
    "composition + length + 3 physchem": (
        [f"frac_{a}" for a in AMINO_ACIDS] + ["length", "charge_net", "gravy", "frac_KR"]),
}


def add_composition(df):
    for a in AMINO_ACIDS:
        df[f"frac_{a}"] = df["sequence"].str.count(a) / df["length"]
    return df


def load_embeddings(path):
    import pandas as pd

    data = np.load(path, allow_pickle=True)
    emb = pd.DataFrame(data["embeddings"],
                       columns=[f"emb_{i}" for i in range(data["embeddings"].shape[1])])
    emb["ID_Peptide"] = [str(i) for i in data["ids"]]
    return emb

def plot_length_distribution(amp_lengths, non_amp_lengths, title, path, figsize=(8, 5), base=12):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plot_style import apply_style, POS_COLOR, NEG_COLOR, INK, save

    apply_style(base)
    bins = list(range(0, 105, 5))
    fig, ax = plt.subplots(figsize=figsize)
    for lengths, color, line in ((amp_lengths, POS_COLOR, "-"), (non_amp_lengths, NEG_COLOR, "--")):
        ax.hist(lengths, bins=bins, density=True, histtype="stepfilled",
                color=color, alpha=0.18, linewidth=0)
        ax.hist(lengths, bins=bins, density=True, histtype="step",
                color=color, linewidth=1.8, linestyle=line)
    ax.set_xlabel("Sequence length [aa]")
    ax.set_ylabel("Density")
    if title:
        ax.set_title(title, loc="left", color=INK)
    ax.legend(handles=[
        Line2D([0], [0], color=POS_COLOR, linewidth=1.8, label="AMP (label 1)"),
        Line2D([0], [0], color=NEG_COLOR, linewidth=1.8, linestyle="--", label="non-AMP (label 0)"),
    ])
    save(fig, path)


def length_match_bin(n):
    n = int(n)
    if n <= 40:
        return n
    return 40 + 5 * ((n - 41) // 5 + 1)


def match_negatives_by_length(negatives, pos_lengths, ratios, seed):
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
    from Bio import Align
    from Bio.Align import substitution_matrices
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM45")
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1
    return aligner


def sequence_identity(aligner, a, b):
    alignment = aligner.align(a, b)[0]
    blocks_a, blocks_b = alignment.aligned
    same = 0
    columns = 0
    for (a0, a1), (b0, b1) in zip(blocks_a, blocks_b):
        columns += a1 - a0
        same += sum(x == y for x, y in zip(a[a0:a1], b[b0:b1]))
    return same / (len(a) + len(b) - columns)


def match_negatives_by_properties(negatives, positives, columns):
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


PAIR_MIN_IDENTITY = 0.4
PAIR_SCORE_CUTOFF = 0.8
PAIR_CHUNK = 100
_PAIR_STATE = {}


def _init_pairs(seqs, order):
    _PAIR_STATE["seqs"] = seqs
    _PAIR_STATE["order"] = order
    _PAIR_STATE["lengths"] = [len(x) for x in seqs]
    _PAIR_STATE["aligner"] = make_aligner()


def _pairs_of(indices):
    seqs, order = _PAIR_STATE["seqs"], _PAIR_STATE["order"]
    lengths, aligner = _PAIR_STATE["lengths"], _PAIR_STATE["aligner"]
    n = len(seqs)
    edges = []
    compared = 0
    for a in indices:
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if lengths[i] < PAIR_MIN_IDENTITY * lengths[j]:
                break
            compared += 1
            if aligner.score(seqs[i], seqs[j]) / lengths[j] < PAIR_SCORE_CUTOFF:
                continue
            value = sequence_identity(aligner, seqs[i], seqs[j])
            if value >= PAIR_MIN_IDENTITY:
                edges.append((i, j, value))
    return edges, compared


def all_pairs(seqs, workers):
    n = len(seqs)
    order = [int(i) for i in np.argsort([len(x) for x in seqs], kind="stable")]
    chunks = [list(range(k, min(k + PAIR_CHUNK, n))) for k in range(0, n, PAIR_CHUNK)]
    edges, compared, done = [], 0, 0
    start = time.time()

    def collect(result):
        nonlocal compared, done
        part, c = result
        edges.extend(part)
        compared += c
        done += 1
        if done % 20 == 0 or done == len(chunks):
            print(f"  {done}/{len(chunks)} parts, {compared} pairs compared, {len(edges)} similar pairs, "
                  f"{time.time() - start:.0f} s")

    if workers <= 1:
        _init_pairs(seqs, order)
        for chunk in chunks:
            collect(_pairs_of(chunk))
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, initializer=_init_pairs, initargs=(seqs, order)) as pool:
            for result in pool.imap_unordered(_pairs_of, chunks):
                collect(result)
    return edges


def connected_groups(n, edges, threshold):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, value in edges:
        if value >= threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    return pd.factorize(np.array([find(i) for i in range(n)]))[0]
