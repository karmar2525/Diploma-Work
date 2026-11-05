import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import runpy
import shutil
import subprocess
from pathlib import Path
from config import out_dir, neg_identity

# cd-hit needs a word size (-n) that matches the identity threshold
WORD_SIZE = {0.4: 2, 0.5: 3, 0.6: 4, 0.7: 5}

def find_tool(name):
    # pycharm does not always see the PATH from the terminal so check the homebrew folders too
    path = shutil.which(name)
    if path:
        return path
    for folder in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(folder) / name
        if candidate.exists():
            return str(candidate)
    sys.exit(f"{name} not found, install it with: brew install cd-hit")

def run_cmd(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

def cdhit_positives():
    # cluster the positives at 40, 50 and 70% identity
    tool = find_tool("cd-hit")
    for thr in (0.4, 0.5, 0.7):
        run_cmd([
            tool,
            "-i", str(out_dir / "positives_for_cdhit.fasta"),
            "-o", str(out_dir / f"positives_cdhit{round(thr * 100)}.fasta"),
            "-c", str(thr), "-n", str(WORD_SIZE[thr]), "-d", "0",
        ])

def cdhit_negatives():
    # remove negatives that are too similar to any positive
    tool = find_tool("cd-hit-2d")
    run_cmd([
        tool,
        "-i", str(out_dir / "positives_for_cdhit.fasta"),
        "-i2", str(out_dir / "negatives_raw_long.fasta"),
        "-o", str(out_dir / "negatives_clean.fasta"),
        "-c", str(neg_identity), "-n", str(WORD_SIZE[neg_identity]), "-d", "0",
    ])

# the order matters, every step reads files from the previous ones
steps = [
    "01_build_positives.py",
    "02_dbaasp_activity.py",
    "03_hemolytik2.py",
    "04_merge_toxicity.py",
    "05_filter_positives.py",
    cdhit_positives,
    "06_build_negatives.py",
    "07_negatives_fasta.py",
    cdhit_negatives,
    "08_filter_negatives.py",
    "09_build_labels.py",
    "20_regroup_positives.py",
    "10_build_master_table.py",
    "11_conversion_audit.py",
]

if __name__ == "__main__":
    for step in steps:
        name = step if isinstance(step, str) else step.__name__
        print(f"\n {name} \n")
        if isinstance(step, str):
            runpy.run_path(step, run_name="__main__")
        else:
            step()
    print("\ndone")