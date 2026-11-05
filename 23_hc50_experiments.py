import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import out_dir, esm_model_name

# compare interval-aware HC50 models and extra hemolytik peptides
# interval loss treats bounds as ranges instead of exact values
# extra peptides are used only when not closely related to validation or test peptides
# validation uses the same dev folds as 17_modules.py; the test set is untouched
# scores: interval R2, exact-value R2 and spearman correlation

TAG = esm_model_name.split("/")[-1]
N_FOLDS = 5
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)    # interval model penalty strengths
EXTRA_WEIGHTS = (1.0, 0.3)                # extra peptide weights

def point_estimate(low, high):
    # use the value, bound or interval midpoint
    if np.isfinite(low) and np.isfinite(high):
        return (low + high) / 2
    return low if np.isfinite(low) else high

def distance_to_interval(pred, low, high):
    return np.maximum(low - pred, 0.0) + np.maximum(pred - high, 0.0)

def fit_interval_linear(X, low, high, weight, alpha):
    # minimize weighted squared distance to intervals with L2 penalty
    n, d = X.shape
    w = weight / weight.sum()

    def objective(params):
        beta, b = params[:d], params[d]
        pred = X @ beta + b
        below = np.maximum(low - pred, 0.0)
        above = np.maximum(pred - high, 0.0)
        loss = (w * (below ** 2 + above ** 2)).sum() + alpha * (beta ** 2).sum()
        grad_pred = w * (-2.0 * below + 2.0 * above)
        grad = np.concatenate([X.T @ grad_pred + 2.0 * alpha * beta, [grad_pred.sum()]])
        return loss, grad

    start = np.zeros(d + 1)
    result = minimize(objective, start, jac=True, method="L-BFGS-B")
    return result.x[:d], result.x[d]

def choose_alpha(X, low, high, weight, groups):
    # choose the penalty by group cross-validation within the training data
    scores = {alpha: [] for alpha in ALPHAS}
    for tr, va in GroupKFold(n_splits=3).split(X, groups=groups):
        for alpha in ALPHAS:
            beta, b = fit_interval_linear(X[tr], low[tr], high[tr], weight[tr], alpha)
            dist = distance_to_interval(X[va] @ beta + b, low[va], high[va])
            scores[alpha].append(np.mean(dist ** 2))
    return min(ALPHAS, key=lambda a: np.mean(scores[a]))

def scores_for(pred, low, high, estimate, train_mean):
    dist = distance_to_interval(pred, low, high)
    dist_mean = distance_to_interval(np.full(len(pred), train_mean), low, high)
    r2_interval = 1.0 - (dist ** 2).sum() / (dist_mean ** 2).sum()

    exact = low == high
    if exact.sum() >= 5:
        r2_exact = 1.0 - ((pred[exact] - estimate[exact]) ** 2).sum() / \
            ((estimate[exact] - train_mean) ** 2).sum()
    else:
        r2_exact = np.nan
    return {"r2_interval": r2_interval, "r2_exact": r2_exact,
            "spearman": spearmanr(pred, estimate)[0]}

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    intervals = pd.read_csv(out_dir / "hc50_human_intervals.csv")
    pairs = pd.read_csv(out_dir / "hc50_extra_similar_pairs.csv")

    emb = np.load(out_dir / f"embeddings_hc50_{TAG}.npz", allow_pickle=True)
    vector = dict(zip([str(i) for i in emb["ids"]], emb["embeddings"]))

    # keep the same dev rows and folds as 17_modules.py
    ours = master[(master["split"] == "dev") & master["HC50_human_log10"].notna()].reset_index(drop=True)
    by_seq = intervals.drop_duplicates("sequence").set_index("sequence")
    low = np.array([by_seq.loc[s, "log_low"] if s in by_seq.index else y
                    for s, y in zip(ours["sequence"], ours["HC50_human_log10"])], dtype=float)
    high = np.array([by_seq.loc[s, "log_high"] if s in by_seq.index else y
                     for s, y in zip(ours["sequence"], ours["HC50_human_log10"])], dtype=float)
    estimate = ours["HC50_human_log10"].values.astype(float)
    X_ours = np.array([vector[s] for s in ours["sequence"]], dtype=float)
    groups = ours["group_id"].values
    print(f"our dev peptides: {len(ours)}, exact: {int((low == high).sum())}, "
          f"lower bound only: {int(np.isinf(high).sum())}, upper bound only: {int(np.isinf(low).sum())}")

    # extra Hemolytik peptides
    extra = intervals[~intervals["in_our_amps"]].reset_index(drop=True)
    extra_low, extra_high = extra["log_low"].values, extra["log_high"].values
    extra_estimate = np.array([point_estimate(a, b) for a, b in zip(extra_low, extra_high)])
    X_extra = np.array([vector[s] for s in extra["sequence"]], dtype=float)
    blocked_by_test = extra["similar_to_test"].values
    print(f"extra peptides: {len(extra)}, never usable (relatives of the test set): {int(blocked_by_test.sum())}")

    # model, training data and extra peptide weight
    models = [("ridge", "ours", None), ("interval", "ours", None), ("ridge", "ours + extra", 1.0)]
    models += [("interval", "ours + extra", w) for w in EXTRA_WEIGHTS]

    rows = {m: [] for m in models}
    folds = GroupKFold(n_splits=N_FOLDS).split(np.zeros(len(ours)), estimate, groups)
    for number, (train, val) in enumerate(folds, start=1):
        val_seqs = set(ours.loc[val, "sequence"])
        relatives = set(pairs[pairs["our_sequence"].isin(val_seqs)]["extra_sequence"])
        usable = ~(extra["sequence"].isin(relatives).values | blocked_by_test)
        print(f"fold {number}: {len(train)} training and {len(val)} validation peptides of ours, "
              f"{int(usable.sum())} extra peptides can be used")

        for kind, data, extra_weight in models:
            X_tr, lo_tr, hi_tr, est_tr = X_ours[train], low[train], high[train], estimate[train]
            w_tr = np.ones(len(train))
            g_tr = groups[train]
            if data == "ours + extra":
                X_tr = np.vstack([X_tr, X_extra[usable]])
                lo_tr = np.concatenate([lo_tr, extra_low[usable]])
                hi_tr = np.concatenate([hi_tr, extra_high[usable]])
                est_tr = np.concatenate([est_tr, extra_estimate[usable]])
                w_tr = np.concatenate([w_tr, np.full(int(usable.sum()), extra_weight)])
                # keep each extra peptide separate in inner cross-validation
                g_tr = np.concatenate([g_tr, [f"extra_{i}" for i in np.where(usable)[0]]])

            scaler = StandardScaler().fit(X_tr)
            Z_tr, Z_val = scaler.transform(X_tr), scaler.transform(X_ours[val])
            train_mean = np.average(est_tr, weights=w_tr)

            if kind == "ridge":
                model = make_pipeline(StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000, 10000]))
                model.fit(X_tr, est_tr, ridgecv__sample_weight=w_tr)
                pred = model.predict(X_ours[val])
            else:
                alpha = choose_alpha(Z_tr, lo_tr, hi_tr, w_tr, g_tr)
                beta, b = fit_interval_linear(Z_tr, lo_tr, hi_tr, w_tr, alpha)
                pred = Z_val @ beta + b

            rows[(kind, data, extra_weight)].append(
                scores_for(pred, low[val], high[val], estimate[val], train_mean))

    table = []
    for (kind, data, extra_weight), folds_scores in rows.items():
        frame = pd.DataFrame(folds_scores)
        row = {"model": kind, "training data": data,
               "extra weight": "" if extra_weight is None else extra_weight}
        for col in frame.columns:
            row[col] = frame[col].mean()
            row[col + "_sd"] = frame[col].std()
        table.append(row)
    table = pd.DataFrame(table)

    print("\nscores on our validation peptides, mean over the folds (sd = standard deviation between folds)")
    print(table.round(3).to_string(index=False))
    path = out_dir / f"hc50_experiments_{TAG}.csv"
    table.to_csv(path, index=False)
    print(f"\nsaved: {path}")

if __name__ == "__main__":
    main()
