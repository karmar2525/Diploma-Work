# AMP prediction

Code for my bachelor's thesis on predicting antimicrobial peptides (AMP) with machine learning.

## What it does

1. Builds a table of AMP and non-AMP peptides with labels (MIC, HC50, toxic, active against C. albicans).
2. Turns the sequences into ESM-2 embeddings.
3. Trains simple models on them and compares the results.

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Put the downloaded databases into a folder called `Bazy Danych` next to the scripts.
3. Build the data: `python run_all.py` (it needs cd-hit: `brew install cd-hit`)
4. Models: `python 14_embed_esm2.py`, then `12_baseline.py`, `13_baseline_regression.py`,
   `15_baseline_embeddings.py` and `16_train.py`

## Files

- `01` to `11`: building the data (01-05 positives, 06-08 negatives, 09 labels, 10 master table, 11 unit check)
- `12`, `13`: baseline models on simple features
- `14`: ESM-2 embeddings
- `15`: baseline models on the embeddings
- `16`: network with three outputs
- `config.py`: paths and settings
- `compare_thresholds.py`: compares the 40, 50 and 60% filters for the negatives
- `check_examples.py`: shows the raw measurements behind a few labels
