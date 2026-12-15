import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import gzip
import io

import pandas as pd

from config import out_dir


def read_table(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    sep = "\t" if lines[0].count("\t") >= lines[0].count(",") else ","
    return pd.read_csv(io.StringIO("".join(lines)), sep=sep)


def find(columns, include, exclude=(), exact=()):
    for c in columns:
        if c.lower() in exact:
            return c
    for c in columns:
        low = c.lower()
        if any(k in low for k in include) and not any(k in low for k in exclude):
            return c
    return None


def to_label(values, positive):
    if positive is not None:
        return (values.astype(str) == positive).astype(int)
    text = values.astype(str).str.lower().str.strip()
    if text.isin(["0", "1", "true", "false", "0.0", "1.0"]).all():
        return text.isin(["1", "true", "1.0"]).astype(int)
    return (text.str.startswith("amp") | text.isin(["yes", "positive", "antimicrobial"])).astype(int)


def main(argv=None):
    parser = argparse.ArgumentParser(description="converts the output of a predictor for benchmark.py")
    parser.add_argument("--name", required=True, help="name of the tool, used in the name of the file")
    parser.add_argument("--input", required=True, help="the output table of the tool")
    parser.add_argument("--sequence-col")
    parser.add_argument("--score-col")
    parser.add_argument("--label-col")
    parser.add_argument("--positive-label", help="value of the label column that means an AMP")
    args = parser.parse_args(argv)

    table = read_table(args.input)
    columns = list(table.columns)
    sequence_col = args.sequence_col or find(columns, ["sequence"], ["id", "length"], exact=("sequence", "seq", "peptide"))
    score_col = args.score_col or find(columns, ["prob", "score"], ["non", "hemol", "log"])
    label_col = args.label_col or find(columns, ["predict", "class", "is_"], ["family", "prob", "hemol"])
    print(f"columns of the file: {columns}")
    print(f"sequence: {sequence_col}, score: {score_col}, label: {label_col}")
    if sequence_col is None or (score_col is None and label_col is None):
        sys.exit("the sequence column and a score or a label column are needed, give them with --sequence-col, "
                 "--score-col and --label-col")

    result = pd.DataFrame({"sequence": table[sequence_col].astype(str).str.upper().str.strip()})
    if score_col is not None:
        result["score"] = pd.to_numeric(table[score_col], errors="coerce")
    if label_col is not None:
        result["predicted"] = to_label(table[label_col], args.positive_label)
    result = result.dropna(subset=["score"] if score_col is not None else None).drop_duplicates("sequence")

    path = out_dir / f"benchmark_{args.name.replace(' ', '_')}.csv"
    result.to_csv(path, index=False)

    expected = out_dir / "benchmark_sequences.csv"
    if expected.exists():
        found = result["sequence"].isin(set(pd.read_csv(expected)["sequence"])).sum()
        total = pd.read_csv(expected)["sequence"].nunique()
        print(f"{found} of {total} test sequences have a prediction ({found / total:.1%})")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
