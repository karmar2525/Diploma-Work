import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amp_core import check_sequence, hybrid_matrix, make_esm_embedder, read_fasta

model_dir = Path(__file__).resolve().parent / "amp_preprocessing" / "final_model"
MODELS = {
    "AMP_score": model_dir / "amp_model.joblib",
    "hemolytic_activity_score": model_dir / "toxic_model.joblib",
    "antifungal_score": model_dir / "antifungal_model.joblib",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", nargs="?", help="one peptide sequence")
    parser.add_argument("--fasta", help="a FASTA file with many sequences")
    parser.add_argument("--out", help="save the table as csv")
    args = parser.parse_args()

    if args.fasta:
        names, seqs = read_fasta(args.fasta)
    elif args.sequence:
        names, seqs = ["input"], [args.sequence]
    else:
        parser.error("give a sequence or --fasta")

    rows, valid_names, valid_seqs = [], [], []
    for name, seq in zip(names, seqs):
        try:
            valid_seqs.append(check_sequence(seq))
            valid_names.append(name)
        except ValueError as e:
            rows.append({"name": name, "sequence": seq, "error": str(e)})

    if valid_seqs:
        X = hybrid_matrix(valid_seqs, make_esm_embedder())
        table = pd.DataFrame({"name": valid_names, "sequence": valid_seqs})
        for column, path in MODELS.items():
            bundle = joblib.load(path)
            table[column] = bundle["model"].predict_proba(X)[:, 1].round(3)
        table["is_AMP"] = table["AMP_score"] >= 0.5
        rows = table.to_dict("records") + rows

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    print("\nAMP_score: prediction score for a potent AMP (MIC <= 32 ug/ml) against a putative non-AMP")
    print("hemolytic_activity_score: high hemolytic activity on human erythrocytes (HC50 < 100 ug/ml), "
          "preliminary prediction module, cross-validated AUROC about 0.73")
    print("antifungal_score: exploratory model with limited predictive performance, "
          "cross-validated AUROC about 0.54, close to random")
    print("The hemolytic activity and antifungal models were trained on labeled subsets of AMPs "
          "and were not validated for arbitrary peptide sequences")
    if args.out:
        result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
