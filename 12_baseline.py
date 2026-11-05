# baseline classifiers on the hand-made features (older labels)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import out_dir
from evaluation import make_classifiers, run_classification_task
from utils import add_composition, FEATURE_SETS

def main():
    master = pd.read_csv(out_dir / "master_table.csv", low_memory=False)
    master = add_composition(master)

    # only the dev part, the frozen test set is not used here
    dev = master[master["split"] == "dev"]
    print(f"dev rows: {len(dev)}")

    # the toxic and antifungal labels exist only for some of the amps
    tasks = [
        ("AMP vs non-AMP", dev, "label"),
        ("toxic (amps with a Toxic label)", dev[dev["Toxic"].notna()], "Toxic"),
        ("active against C. albicans", dev[dev["Antifungal_Calbicans"].notna()],
         "Antifungal_Calbicans"),
    ]

    results = [run_classification_task(name, df, label, FEATURE_SETS, make_classifiers())
               for name, df, label in tasks]
    pd.concat(results, ignore_index=True).to_csv(out_dir / "baseline_results.csv", index=False)

    print("\nauprc of a random model is the positive rate")
    print(f"saved: {out_dir / 'baseline_results.csv'}")


if __name__ == "__main__":
    main()