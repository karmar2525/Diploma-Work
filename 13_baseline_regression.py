# baseline regression on the hand-made features (older labels)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from config import out_dir
from evaluation import REGRESSION_TARGETS, make_regressors, run_regression_target
from utils import add_composition, FEATURE_SETS

# only these two sets of features, the others make little sense for regression
USED_SETS = ["3 physchem", "composition + length + 3 physchem"]

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)

    # only the dev part, the frozen test set is not used here
    dev = master[master["split"] == "dev"]
    print(f"dev rows: {len(dev)}")

    feature_sets = {name: FEATURE_SETS[name] for name in USED_SETS}

    rows = []
    for target_name, (y_col, heads) in REGRESSION_TARGETS.items():
        df = dev[dev[y_col].notna()].copy()
        rows.extend(run_regression_target(target_name, y_col, df, heads,
                                          feature_sets, make_regressors()))

    pd.DataFrame(rows).to_csv(out_dir / "baseline_regression_results.csv", index=False)

    print("\nrmse_mean_model is the error of always predicting the mean of the training labels")
    print("r2 close to 0 means the model is no better than that")
    print(f"saved: {out_dir / 'baseline_regression_results.csv'}")

if __name__ == "__main__":
    main()