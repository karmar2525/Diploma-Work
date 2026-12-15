import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

from config import out_dir, random_seed, esm_model_name


TAG = esm_model_name.split("/")[-1]
DONE_FILE = out_dir / "final_test_done.txt"
OUR_NAME = "ESM-2 + hand-made + logistic regression (this study)"
OUR_MODEL = "ESM-2 + hand-made + logistic regression"
TASKS = [
    ("negatives of the same lengths", "amp_set_1to1", "module 1: AMP vs non-AMP, negatives of the same lengths"),
    ("harder negatives", "amp_set_matched", "module 1: AMP vs non-AMP, harder negatives"),
]


def metrics(y, score, predicted):
    result = {"auroc": np.nan, "auprc": np.nan}
    if score is not None and len(np.unique(y)) > 1:
        result = {"auroc": roc_auc_score(y, score), "auprc": average_precision_score(y, score)}
    if predicted is None or len(np.unique(y)) < 2:
        return {**result, "mcc": np.nan, "f1": np.nan, "accuracy": np.nan}
    return {**result, "mcc": matthews_corrcoef(y, predicted), "f1": f1_score(y, predicted, zero_division=0),
            "accuracy": accuracy_score(y, predicted)}


def merge_predictions(test, predictions):
    if "ID_Peptide" in predictions.columns:
        predictions = predictions.drop(columns=["sequence"], errors="ignore").drop_duplicates("ID_Peptide")
        return test.merge(predictions, on="ID_Peptide", how="inner")
    return test.merge(predictions.drop_duplicates("sequence"), on="sequence", how="inner")


def score_tool(name, task_name, test, predictions, n_boot, threshold, restrict=None, subset="all"):
    data = merge_predictions(test, predictions)
    if restrict is not None:
        data = data[data["sequence"].isin(restrict)]
    coverage = len(data) / len(test)
    if len(data) < 10:
        print(f"{name}, {task_name}: only {len(data)} peptides have a prediction, skipped")
        return []
    y = data["y"].values.astype(int)
    score = data["score"].values if "score" in data else None
    if "predicted" in data:
        predicted = data["predicted"].values.astype(int)
    else:
        predicted = (score >= threshold).astype(int)
    estimate = metrics(y, score, predicted)

    rng = np.random.RandomState(random_seed)
    groups = data["group_id"].values
    members = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    names = list(members)
    draws = []
    for _ in range(n_boot):
        chosen = rng.choice(len(names), size=len(names), replace=True)
        index = np.concatenate([members[names[i]] for i in chosen])
        draws.append(metrics(y[index], None if score is None else score[index], predicted[index]))

    rows = []
    for metric_name, value in estimate.items():
        values = np.array([d[metric_name] for d in draws], dtype=float)
        values = values[~np.isnan(values)]
        low, high = (np.percentile(values, 2.5), np.percentile(values, 97.5)) if len(values) else (np.nan, np.nan)
        rows.append({"task": task_name, "tool": name, "subset": subset, "metric": metric_name, "estimate": value,
                     "ci_low": low, "ci_high": high, "n_scored": len(data), "coverage": round(coverage, 3)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark of other predictors on the test set of module 1")
    parser.add_argument("--export", action="store_true", help="write the test sequences without labels")
    parser.add_argument("--predictions", nargs="*", default=[], help='"name=file.csv" for every tool')
    parser.add_argument("--threshold", type=float, default=0.5, help="threshold for a score without a predicted label")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--tools-only", action="store_true",
                        help="score only the other tools, without the model of this study "
                             "(possible before the final evaluation, it does not need the predictions of the model)")
    args = parser.parse_args(argv)

    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    test = master[master["split"] == "final_test"]

    if args.export:
        rows = test[(test["amp_set_1to1"] == 1) | (test["amp_set_matched"] == 1)][["ID_Peptide", "sequence"]]
        rows = rows.drop_duplicates("ID_Peptide")
        rows.to_csv(out_dir / "benchmark_sequences.csv", index=False)
        with open(out_dir / "benchmark_sequences.fasta", "w") as f:
            for i, s in zip(rows["ID_Peptide"], rows["sequence"]):
                f.write(f">{i}\n{s}\n")
        print(f"{len(rows)} test sequences written to benchmark_sequences.fasta and benchmark_sequences.csv in {out_dir}")
        return

    if not args.predictions:
        sys.exit("nothing to do, use --export or --predictions")
    if not args.tools_only and not DONE_FILE.exists():
        sys.exit("the model of this study is added here, so the final evaluation has to be done first "
                 "(python 26_final_test.py --final), or use --tools-only for the other tools alone")

    tools = {}
    for item in args.predictions:
        name, path = item.split("=", 1)
        tools[name] = pd.read_csv(path)
    ours = None if args.tools_only else pd.read_csv(out_dir / f"final_test_predictions_{TAG}.csv")

    rows = []
    for label, column, task_name in TASKS:
        task = test[test[column] == 1][["ID_Peptide", "sequence", "label", "group_id"]].rename(columns={"label": "y"})
        everyone = dict(tools)
        if ours is not None:
            mine = ours[(ours["task"] == task_name) & (ours["model"] == OUR_MODEL)][["ID_Peptide", "score"]]
            everyone = {OUR_NAME: mine, **tools}
        for name, predictions in everyone.items():
            rows += score_tool(name, label, task, predictions, args.bootstrap, args.threshold)
        common = set(task["sequence"])
        for predictions in everyone.values():
            common &= set(merge_predictions(task, predictions)["sequence"])
        print(f"{label}: {len(common)} of {len(task)} test peptides have a prediction of every tool")
        if len(everyone) > 1 and len(common) >= 10:
            for name, predictions in everyone.items():
                rows += score_tool(name, label, task, predictions, args.bootstrap, args.threshold,
                                   restrict=common, subset="common peptides")

    table = pd.DataFrame(rows)
    result_name = "benchmark_results_tools_only.csv" if args.tools_only else "benchmark_results.csv"
    table.to_csv(out_dir / result_name, index=False)
    for subset, part in table.groupby("subset"):
        print(f"\n{subset}")
        print(part.pivot_table(index=["task", "tool"], columns="metric", values="estimate").round(3).to_string())
    print(f"\nsaved: {result_name} in {out_dir}")


if __name__ == "__main__":
    main()
