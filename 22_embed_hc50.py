import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util
import numpy as np
import pandas as pd
from config import out_dir, esm_model_name, embed_batch_size

# ESM-2 embeddings for all human HC50 peptides, including extra Hemolytik data
# use the same model and pooling as 14_embed_esm2.py
# embeddings are keyed by sequence for 23_hc50_experiments.py
# run: python 22_embed_hc50.py

def load_module(path):
    # load a module whose filename starts with a digit
    spec = importlib.util.spec_from_file_location("embed14", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    embed14 = load_module(os.path.join(here, "14_embed_esm2.py"))

    master = pd.read_csv(out_dir / "master_table.csv", usecols=["sequence", "HC50_human_log10"],
                         low_memory=False)
    ours = set(master[master["HC50_human_log10"].notna()]["sequence"])
    intervals = pd.read_csv(out_dir / "hc50_human_intervals.csv")
    seqs = sorted(ours | set(intervals["sequence"]))
    print(f"{len(seqs)} peptides ({len(ours)} of ours, {len(set(intervals['sequence']) - ours)} extra)")

    embed = embed14.make_esm_embedder(esm_model_name)
    vectors = embed14.embed_all(seqs, embed, embed_batch_size)
    print(f"embeddings: {vectors.shape}, nan: {bool(np.isnan(vectors).any())}")

    tag = esm_model_name.split("/")[-1]
    path = out_dir / f"embeddings_hc50_{tag}.npz"
    np.savez_compressed(path, ids=np.array(seqs, dtype=str), embeddings=vectors)
    print(f"saved: {path}")

if __name__ == "__main__":
    main()
