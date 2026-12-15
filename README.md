# Prediction of antimicrobial peptides

This repository contains the code of the bachelor's thesis "Application of Machine Learning in the Prediction of Antimicrobial Peptides". The project has three modules:

1. AMP prediction: checks if a peptide is an AMP and whether it is potent.
2. Hemolytic activity prediction: predicts the toxicity of peptides on human red blood cells (HC50), with regression and classification.
3. Activity prediction: checks if peptides are active against Gram-positive bacteria, Gram-negative bacteria and fungi, including C. albicans.

## How to run

1. Install the packages: `pip install -r requirements.txt`

2. Prepare the data. Either put the databases in a folder called `Bazy Danych`, next to the scripts, and run `python run_all.py` (this needs cd-hit, for example `brew install cd-hit`), or put the ready `master_table.csv` file into the `amp_preprocessing` folder. The databases were downloaded between June and October 2026, so newer versions may differ. [link to the data]

3. Generate the ESM-2 embeddings: `python 14_embed_esm2.py`

4. Run the three modules with the frozen embeddings: `python 17_modules.py`

5. Fine-tuning (a GPU is needed): `python 18_finetune.py`. Without arguments it only shows the options. Check the setup with `python 18_finetune.py --dry-run`, then for example `python 18_finetune.py --task all --mode lora`.

Options of the fine-tuning script:

- `--task amp|hc50|candida|all` – which task to train
- `--mode head|last|lora|full` – how much of the model is trained (`lora` needs `pip install peft`)
- `--model` – the ESM-2 model, for example `facebook/esm2_t30_150M_UR50D`
- `--epochs`, `--lr`, `--batch-size`, `--seed` – training settings
- `--val-fraction` – part of the training data used for validation (default 0.1)
- `--patience` – epochs without improvement before the training stops (default 2)

The results are saved in `amp_preprocessing/` as `finetune_*_results_*.csv`, in the same format as the results of `17_modules.py`, together with the training settings. The loss of each epoch is saved in `finetune_curves_*.csv`. Every run starts from the original ESM-2 weights. The validation part is not used for training; it is used to choose the best epoch and to stop the training. The validation fold of the cross-validation is never used for training.

## Predicting new peptides

The final models are trained on the development set only:

`python train_final.py`

They are saved in `amp_preprocessing/final_model/`. Then you can use them in two ways:

- command line: `python predict.py SEQUENCE` or `python predict.py --fasta peptides.fasta --out predictions.csv`
- web application: `streamlit run app.py`

Sequences with letters other than the 20 standard amino acids, or with a length outside 5–100, are skipped. For every valid sequence the output has three scores: `AMP_score`, `hemolytic_activity_score` and `antifungal_score`.

## Evaluation rules

- Models are compared with 5-fold cross-validation on the rows where `split == dev`.
- The folds contain whole `group_id` groups, so similar sequences are never split between training and validation.
- The `final_test` data is used only once, at the end.
- Positive AMPs are grouped by sequence similarity with `20_regroup_positives.py`, with a threshold of 0.6. Peptides with at least 60% identity have the same `group_id`.
- `19_data_audit.py` checks the maximum similarity between the validation or test peptides and the training peptides, and also the composition and origin of the data and UMAP plots.

## Columns of master_table.csv

- `sequence` – peptide sequence
- `label` – 1 for AMP, 0 for non-AMP
- `group_id` – group of similar sequences
- `split` – `dev` or `final_test`

Module 1:

- `amp_set_1to1` – potent AMPs and negative examples with the same lengths
- `amp_set_matched` – harder set, negatives also have similar charge, hydrophobicity and K+R content
- `Strong_AMP` – 1 if the MIC is 32 ug/ml or lower against at least one organism, 0 if the MIC is known but higher

Module 2:

- `HC50_human_log10` – HC50 for human red blood cells, including ranges
- `HC50_human_exact_log10` – exact values only
- `Toxic_human` – 1 if HC50 is below 100 ug/ml

Module 3 (1 means MIC of 32 ug/ml or lower, 0 means higher):

- `Active_Gram_pos`, `Active_Gram_neg`, `Active_fungal`, `Antifungal_Calbicans`
- `MIC_best_log10` – the lowest MIC of the peptide

## Files

Data preparation:

- `01` to `11` – `01–05` positive examples, `06–08` negative examples, `09` labels, `10` master table, `11` unit check
- `20_regroup_positives.py` – similarity groups, runs between `09` and `10`

Models:

- `12`, `13`, `15` – baseline models with older labels
- `14_embed_esm2.py` – ESM-2 embeddings
- `16_train.py` – earlier neural network experiment with three outputs
- `17_modules.py` – the three modules with frozen embeddings
- `17b_hybrid.py` – handcrafted features, ESM-2 embeddings and their combination
- `18_finetune.py` – fine-tuning of ESM-2

Experiments and evaluation:

- `21_hc50_intervals.py` – HC50 ranges such as `>200`
- `22_embed_hc50.py` – embeddings for HC50
- `23_hc50_experiments.py` – HC50 experiments, including the additional Hemolytik peptides
- `24_fungal_experiments.py` – fungal activity, also with the 650M model
- `25_length_ks.py` – Kolmogorov-Smirnov test of sequence lengths
- `26_final_test.py` – final evaluation on the test set with bootstrap confidence intervals. Without arguments it does not read the test data. The real evaluation needs `--final` and is done once.
- `27_compared_models_cv.py` – cross-validation of the compared models
- `19_data_audit.py` – data audit for module 1

Comparison with other tools:

- `benchmark.py` – `--export` writes the test sequences (FASTA and csv) for the other tools, then `--predictions "name=file.csv"` calculates the metrics. The model of this study is added after `26_final_test.py --final`, or use `--tools-only`.
- `benchmark_convert.py` – converts the output of another tool to the format of `benchmark.py`
- `ampgram_score.R` – scores the sequences with AmpGram

Application:

- `amp_core.py` – sequence check, handcrafted features and ESM-2 embedding
- `train_final.py`, `predict.py`, `app.py` – training, command line and web application
- `.streamlit/config.toml` – theme of the application

Other:

- `config.py` – paths and settings
- `utils.py`, `evaluation.py` – shared functions
- `plot_style.py` – style of the figures
- `compare_thresholds.py` – compares 40%, 50% and 60% filters for negative examples
- `check_examples.py` – shows the original measurements behind selected labels
- `check_hc50_mic32.py` – counts HC50 and MIC values and makes plots
