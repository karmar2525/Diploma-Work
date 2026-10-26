import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from config import out_dir, random_seed, esm_model_name
from utils import load_embeddings

# name of the model, used in the file names
TAG = esm_model_name.split("/")[-1]

# fixed settings, chosen before looking at the results and not tuned
HIDDEN = 256
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8           # epochs without improvement before a head stops

# head name: column with its label (empty where the peptide has no label)
HEADS = {
    "AMP vs non-AMP": "label",
    "toxic": "Toxic",
    "active against C. albicans": "Antifungal_Calbicans",
}

SINGLE = "single-task logistic regression"
MULTI = "multi-task network"


class MultiTaskNet(nn.Module):
    # one shared body and one output for every head
    def __init__(self, n_in, n_heads):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT))
        self.out = nn.Linear(HIDDEN // 2, n_heads)

    def forward(self, x):
        return self.out(self.body(x))


def head_losses(logits, y, mask):
    # cross-entropy only where the label exists, averaged for every head
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1)


def train_network(X, Y, M, groups, seed, max_epochs):
    # X, Y and M are the training rows of one fold
    # every head has its own early stopping: the small heads overfit after a few epochs,
    # while the AMP head keeps improving, so one stopping point for all of them does not fit
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 10% of the groups are kept aside to decide when to stop
    fit_idx, stop_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
                             .split(X, groups=groups))
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)
    M = torch.tensor(M, dtype=torch.float32)
    stop = torch.from_numpy(stop_idx)

    n_heads = Y.shape[1]
    model = MultiTaskNet(X.shape[1], n_heads)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)

    best_loss = [np.inf] * n_heads
    best_state = [None] * n_heads
    best_epoch = [0] * n_heads
    waited = [0] * n_heads

    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), BATCH_SIZE):
            batch = torch.from_numpy(order[i:i + BATCH_SIZE])
            optimizer.zero_grad()
            loss = head_losses(model(X[batch]), Y[batch], M[batch]).sum()
            loss.backward()
            optimizer.step()

        # loss of every head on the groups kept aside
        model.eval()
        with torch.no_grad():
            val_losses = head_losses(model(X[stop]), Y[stop], M[stop]).tolist()

        # a head remembers the state where its own loss was the lowest
        for j in range(n_heads):
            if val_losses[j] < best_loss[j]:
                best_loss[j] = val_losses[j]
                best_epoch[j] = epoch + 1
                best_state[j] = copy.deepcopy(model.state_dict())
                waited[j] = 0
            else:
                waited[j] += 1

        # stop when none of the heads has improved for a while
        if min(waited) >= PATIENCE:
            break

    return model, best_state, best_epoch


def predict_per_head(model, best_state, X):
    # every head is read from the epoch where its own validation loss was the lowest
    X = torch.tensor(X, dtype=torch.float32)
    probs = np.zeros((len(X), len(best_state)), dtype=np.float32)
    for j, state in enumerate(best_state):
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            probs[:, j] = torch.sigmoid(model(X))[:, j].numpy()
    return probs


def score(y_true, p):
    # None if the validation fold has only one class
    if len(set(y_true)) < 2:
        return None
    return roc_auc_score(y_true, p), average_precision_score(y_true, p)


def main():
    # "python 16_train_multitask.py test" runs one fold with a few epochs, to check that it works
    test_mode = "test" in sys.argv[1:]

    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    dev = master[master["split"] == "dev"].reset_index(drop=True)
    print(f"dev rows: {len(dev)}")

    # add the embeddings and check that every peptide has one
    emb = load_embeddings(out_dir / f"embeddings_{TAG}.npz")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    dev = dev.merge(emb, on="ID_Peptide", how="left")
    if dev[emb_cols].isna().any().any():
        sys.exit("some peptides have no embedding, run 14_embed_esm2.py again")

    # labels, and a mask that says where the label exists
    labels = dev[list(HEADS.values())]
    M_all = labels.notna().values.astype(np.float32)
    Y_all = labels.fillna(0).values.astype(np.float32)
    X_all = dev[emb_cols].values
    groups = dev["group_id"].values
    for j, head in enumerate(HEADS):
        print(f"{head}: {int(M_all[:, j].sum())} labeled peptides")

    scores = {(head, name): [] for head in HEADS for name in (SINGLE, MULTI)}

    # the same folds for both models, whole groups stay together
    folds = GroupKFold(n_splits=5).split(X_all, groups=groups)
    for fold, (train_idx, val_idx) in enumerate(folds):
        if test_mode and fold > 0:
            break

        scaler = StandardScaler().fit(X_all[train_idx])
        X_train = scaler.transform(X_all[train_idx])
        X_val = scaler.transform(X_all[val_idx])
        Y_train, M_train = Y_all[train_idx], M_all[train_idx]

        start = time.time()
        model, best_state, best_epoch = train_network(
            X_train, Y_train, M_train, groups[train_idx],
            seed=random_seed + fold, max_epochs=5 if test_mode else MAX_EPOCHS)
        P_net = predict_per_head(model, best_state, X_val)
        print(f"fold {fold + 1}: best epoch per head {best_epoch}, {time.time() - start:.0f} s")

        for j, head in enumerate(HEADS):
            has_val = M_all[val_idx, j] == 1
            y_val = Y_all[val_idx, j][has_val].astype(int)

            # the same task with its own logistic regression, trained only on the peptides with this label
            has_train = M_train[:, j] == 1
            logreg = LogisticRegression(C=0.1, max_iter=2000)
            logreg.fit(X_train[has_train], Y_train[has_train, j].astype(int))
            p_single = logreg.predict_proba(X_val[has_val])[:, 1]

            for name, p in ((SINGLE, p_single), (MULTI, P_net[has_val, j])):
                result = score(y_val, p)
                if result is not None:
                    scores[(head, name)].append(result)

    rows = []
    for (head, name), values in scores.items():
        # no fold could be scored
        if not values:
            continue
        arr = np.array(values)
        rows.append({
            "task": head,
            "model": name,
            "auroc": round(arr[:, 0].mean(), 3),
            "auroc_sd": round(arr[:, 0].std(), 3),
            "auprc": round(arr[:, 1].mean(), 3),
            "auprc_sd": round(arr[:, 1].std(), 3),
            "folds_scored": len(arr),
        })
    table = pd.DataFrame(rows)

    print(f"\nresults, embeddings from {TAG}")
    print(table.to_string(index=False))
    print("\nthe same folds are used for both models")

    if not test_mode:
        path = out_dir / f"multitask_results_{TAG}_per_head_stop.csv"
        table.to_csv(path, index=False)
        print(f"saved: {path}")


if __name__ == "__main__":
    main()