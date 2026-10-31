# AMP prediction

Code for my bachelor's thesis on predicting antimicrobial peptides (AMP) with ESM-2.
There are three modules: (1) AMP or not, (2) HC50 on human erythrocytes (regression),
(3) activity against C. albicans.

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Get the data from the shared drive: [link]. Either put the databases into a folder called
   `Bazy Danych` next to the scripts and build the data with `python run_all.py`
   (it needs cd-hit: `brew install cd-hit`), or put the ready `master_table.csv` into a folder
   called `amp_preprocessing`.
3. Embeddings: `python 14_embed_esm2.py`
4. The three modules on the frozen embeddings: `python 17_modules.py`
5. Fine-tuning (needs a GPU). A test run first: `python 18_finetune.py --dry-run`,
   then for example `python 18_finetune.py --task all --mode lora`

## Fine-tuning options

- `--task amp|hc50|candida|all`
- `--mode head|last|lora|full` (`lora` needs `pip install peft`)
- `--model` (for example `facebook/esm2_t30_150M_UR50D`), `--epochs`, `--lr`, `--batch-size`

The results are saved in `amp_preprocessing/` as `finetune_*_results_*.csv`, in the same format as the
results of `17_modules.py`, so the two can be compared.

## Rules

- The models are compared with 5-fold cross-validation on the rows with `split == dev`.
  The folds are made of whole `group_id` groups (similar sequences stay together).
- The part `final_test` is used once, at the end.

## Main columns of `master_table.csv`

- `sequence`, `label` (1 = AMP, 0 = non-AMP), `group_id`, `split` (`dev` or `final_test`)
- module 1: `amp_set_1to1` and `amp_set_1to5` (1 = the row is in the dataset)
- module 2: `HC50_human_log10` (with bounds) and `HC50_human_exact_log10` (exact values only)
- module 3: `Antifungal_Calbicans`

## Files

- `01` to `11`: building the data (01-05 positives, 06-08 negatives, 09 labels, 10 master table, 11 unit check)
- `12`, `13`, `15`: baseline models on simple features and on the embeddings (older labels)
- `14`: ESM-2 embeddings
- `16_train.py`: network with three outputs (an earlier experiment)
- `17_modules.py`: the three modules on the frozen embeddings
- `18_finetune.py`: fine-tuning
- `config.py`: paths and settings, `utils.py` and `evaluation.py`: shared functions
- `compare_thresholds.py`: compares the 40, 50 and 60% filters for the negatives
- `check_examples.py`: shows the raw measurements behind a few labels
- `check_hc50_mic32.py`: counts for HC50 and MIC, and the HC50 plots
