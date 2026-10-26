import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time

import numpy as np
import pandas as pd

from config import out_dir, esm_model_name, embed_batch_size, random_seed

# number of peptides in the test run
n_test = 200


def pick_device(torch):
    # gpu if there is one, then the mac gpu, then the cpu
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_esm_embedder(model_name):
    # load the model once, return a function that turns a list of sequences into vectors
    import torch
    from transformers import AutoTokenizer, EsmModel

    device = pick_device(torch)
    print(f"model: {model_name}, device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()

    def embed(seqs):
        batch = tokenizer(seqs, return_tensors="pt", padding=True)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state

        # average over the residues only, so without the start and end tokens and the padding
        mask = batch["attention_mask"].clone()
        lengths = mask.sum(dim=1)
        mask[:, 0] = 0
        mask[torch.arange(len(seqs), device=mask.device), lengths - 1] = 0
        mask = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    return embed


def embed_all(seqs, embed, batch_size):
    # sort by length so every batch has little padding, then put the vectors back in the original order
    order = np.argsort([len(s) for s in seqs], kind="stable")
    result = None
    start = time.time()

    for i in range(0, len(seqs), batch_size):
        idx = order[i:i + batch_size]
        vectors = embed([seqs[j] for j in idx])
        if result is None:
            result = np.zeros((len(seqs), vectors.shape[1]), dtype=np.float32)
        result[idx] = vectors

        done = i + len(idx)
        if (i // batch_size) % 20 == 0 or done == len(seqs):
            print(f"{done} / {len(seqs)} sequences, {time.time() - start:.0f} s")
    return result


def main():
    master = pd.read_csv(out_dir / "master_table.csv", usecols=["ID_Peptide", "sequence"],
                         low_memory=False)
    n_total = len(master)

    # "python 14_embed_esm2.py test" runs on a small sample to check that everything works
    test_mode = "test" in sys.argv[1:]
    if test_mode:
        master = master.sample(n=n_test, random_state=random_seed).reset_index(drop=True)

    seqs = master["sequence"].tolist()
    embed = make_esm_embedder(esm_model_name)

    start = time.time()
    embeddings = embed_all(seqs, embed, embed_batch_size)
    elapsed = time.time() - start

    print(f"\nembeddings: {embeddings.shape}")
    print(f"nan in the embeddings: {bool(np.isnan(embeddings).any())}")
    if test_mode:
        print(f"time for {len(seqs)} sequences: {elapsed:.0f} s")
        print(f"estimated time for all {n_total}: {elapsed / len(seqs) * n_total / 60:.0f} min")

    tag = esm_model_name.split("/")[-1]
    suffix = "_test" if test_mode else ""
    path = out_dir / f"embeddings_{tag}{suffix}.npz"
    np.savez_compressed(path, ids=np.array(master["ID_Peptide"].tolist(), dtype=str), embeddings=embeddings)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()