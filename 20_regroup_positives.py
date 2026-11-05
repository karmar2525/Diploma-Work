import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import numpy as np
import pandas as pd
from config import out_dir
from utils import make_aligner, sequence_identity

# group positives by sequence identity instead of cd-hit clusters
# the audit found highly similar peptides (>90%) in different cd-hit clusters
# join peptides at the identity threshold; connected groups define group_id
# save groups at 40%, 50% and 60%; config.py selects group_identity
# run after 05 and before 10_build_master_table.py
# run: python 20_regroup_positives.py

THRESHOLDS = (0.4, 0.5, 0.6)
MIN_IDENTITY = min(THRESHOLDS)

# skip pairs with low normalized alignment scores
SCORE_CUTOFF = 0.8

def find_pairs(seqs):
    # compare pairs that may meet the minimum identity
    # skip very different lengths; sorted lengths allow early exit
    aligner = make_aligner()
    lengths = np.array([len(s) for s in seqs])
    order = np.argsort(lengths, kind="stable")
    n = len(seqs)

    edges = []
    compared = aligned = 0
    start = time.time()
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if lengths[i] < MIN_IDENTITY * lengths[j]:
                break
            compared += 1
            if aligner.score(seqs[i], seqs[j]) / lengths[j] < SCORE_CUTOFF:
                continue
            aligned += 1
            identity = sequence_identity(aligner, seqs[i], seqs[j])
            if identity >= MIN_IDENTITY:
                edges.append((i, j, identity))
        if (a + 1) % 1000 == 0:
            print(f"  {a + 1}/{n} sequences, {compared} pairs compared, {aligned} aligned, "
                  f"{len(edges)} similar pairs, {time.time() - start:.0f} s")
    print(f"pairs compared: {compared}, aligned: {aligned}, similar pairs (identity >= "
          f"{MIN_IDENTITY}): {len(edges)}, {time.time() - start:.0f} s")
    return edges

def connected_groups(n, edges, threshold):
    # union-find: connected sequences form one group
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, identity in edges:
        if identity >= threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    return pd.factorize(roots)[0]

def main():
    pos = pd.read_csv(out_dir / "positives_filtered.csv")
    seqs = pos["sequence"].tolist()
    n = len(seqs)
    print(f"{n} positive sequences")

    edges = find_pairs(seqs)

    table = pd.DataFrame({"seq_id": pos["seq_id"], "sequence": pos["sequence"]})
    print("\ngroups by the identity threshold:")
    rows = []
    for threshold in THRESHOLDS:
        pct = round(threshold * 100)
        labels = connected_groups(n, edges, threshold)
        table[f"group_{pct}"] = [f"IG{pct}_{k}" for k in labels]
        sizes = np.bincount(labels)
        top = np.sort(sizes)[::-1]
        rows.append({"identity": threshold, "groups": len(sizes),
                     "singletons": int((sizes == 1).sum()),
                     "largest": int(top[0]), "2nd": int(top[1]) if len(top) > 1 else 0,
                     "3rd": int(top[2]) if len(top) > 2 else 0,
                     "largest group, % of peptides": round(top[0] / n * 100, 1)})
    print(pd.DataFrame(rows).to_string(index=False))

    table.to_csv(out_dir / "positive_groups.csv", index=False)
    print(f"\nsaved: {out_dir / 'positive_groups.csv'}")
    print("next: python 10_build_master_table.py (it uses the group of config.group_identity), "
          "then 17_modules.py and 19_data_audit.py")

if __name__ == "__main__":
    main()
