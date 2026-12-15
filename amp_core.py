import numpy as np
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
LEN_MIN = 5
LEN_MAX = 100
ESM_MODEL = "facebook/esm2_t12_35M_UR50D"

HAND_MADE_NAMES = ([f"frac_{a}" for a in AMINO_ACIDS]
                   + ["length", "charge_net", "gravy", "frac_KR"])


def check_sequence(seq):
    s = str(seq).strip().upper().replace("-", "").replace("*", "")
    if not set(s) <= set(AMINO_ACIDS):
        bad = sorted(set(s) - set(AMINO_ACIDS))
        raise ValueError(f"non-standard characters: {bad}")
    if not LEN_MIN <= len(s) <= LEN_MAX:
        raise ValueError(f"length {len(s)}, allowed {LEN_MIN} to {LEN_MAX}")
    return s


def hand_made_features(seq):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    pa = ProteinAnalysis(seq)
    n = len(seq)
    comp = [seq.count(a) / n for a in AMINO_ACIDS]
    frac_kr = (seq.count("K") + seq.count("R")) / n
    return comp + [n, pa.charge_at_pH(7.0), pa.gravy(), frac_kr]


def hand_made_matrix(seqs):
    return np.array([hand_made_features(s) for s in seqs], dtype=np.float64)


def pick_device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_esm_embedder(model_name=ESM_MODEL):
    import torch
    from transformers import AutoTokenizer, EsmModel

    device = pick_device(torch)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()

    def embed(seqs, batch_size=32):
        order = np.argsort([len(s) for s in seqs], kind="stable")
        result = None
        for i in range(0, len(seqs), batch_size):
            idx = order[i:i + batch_size]
            batch = tokenizer([seqs[j] for j in idx], return_tensors="pt", padding=True)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].clone()
            lengths = mask.sum(dim=1)
            mask[:, 0] = 0
            mask[torch.arange(len(idx), device=mask.device), lengths - 1] = 0
            mask = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy()
            if result is None:
                result = np.zeros((len(seqs), pooled.shape[1]), dtype=np.float32)
            result[idx] = pooled
        return result

    return embed


def hybrid_matrix(seqs, embed):
    return np.hstack([embed(list(seqs)), hand_made_matrix(seqs)])


def read_fasta(path):
    names, seqs = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            names.append(line[1:].split()[0])
            seqs.append("")
        elif line and seqs:
            seqs[-1] += line
    return names, seqs
