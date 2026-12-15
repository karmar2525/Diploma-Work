# AMP prediction

The project has three main parts:

1. **AMP prediction** – checks if a peptide is an AMP or not. It also predicts whether an AMP is strong or weak.
2. **Hemolytic activity prediction (HC50)** – predicts the toxicity of peptides on human red blood cells. It uses both regression and classification.
3. **Activity prediction** – checks if peptides are active against Gram-positive bacteria, Gram-negative bacteria and fungi, including *C. albicans*.

## How to run

1. Install the required packages: `pip install -r requirements.txt`

2. Download the data from the shared drive: [link].

   There are two ways to prepare the data:
   - Put the databases in a folder called `Bazy Danych`, next to the scripts, and run `python run_all.py`. This requires cd-hit (`brew install cd-hit`)
   - or put the ready-to-use `master_table.csv` file into the `amp_preprocessing` folder

3. Generate ESM-2 embeddings: `python 14_embed_esm2.py`

4. Run the three prediction modules using the frozen embeddings: `python 17_modules.py`

5. Run fine-tuning (a GPU is required).

   Running `python 18_finetune.py` without arguments only shows the available options. It does not start training.

   First, you can check the setup with: `python 18_finetune.py --dry-run`

   Then, for example, run: `python 18_finetune.py --task all --mode lora`

## Predicting new peptides

The final models (ESM-2 embeddings + 24 handcrafted features, logistic regression) are trained on the whole development set:

```
python train_final.py
```

The models are saved in `amp_preprocessing/final_model/` (`amp_model.joblib`, `toxic_model.joblib`, `antifungal_model.joblib`).

Then you can predict in two ways:

- command line: `python predict.py PEPTIDE_SEQUENCE`, or `python predict.py --fasta peptides.fasta --out predictions.csv`
- web app: `streamlit run app.py`

The output contains three scores: `AMP_score`, `hemolytic_activity_score` and `antifungal_score`.

## Fine-tuning options

You can choose which task to train: `--task amp|hc50|candida|all`

You can also choose how much of the model to train:

- `--mode head|last|lora|full`
- `lora` requires an additional package: `pip install peft`

Other available settings:

- `--model` – choose the ESM-2 model, for example `facebook/esm2_t30_150M_UR50D`
- `--epochs` – number of training epochs
- `--lr` – learning rate
- `--batch-size` – batch size
- `--seed` – random seed
- `--val-fraction` – part of the training data used for validation (default: 0.1)
- `--patience` – number of epochs without improvement before training stops (default: 2)

## Fine-tuning results

The results are saved in the `amp_preprocessing/` folder.

The files are named `finetune_*_results_*.csv`. They use the same format as the results from `17_modules.py`, so the results can be compared.

Each file also contains the training settings, such as the seed, number of epochs, batch size and learning rate.

The loss for each epoch and each training run is saved in `finetune_curves_*.csv`.

Every training run starts with the original ESM-2 model weights.

Part of the training data (`--val-fraction`) is kept for validation. The model does not learn from this part. It is used to select the best epoch and to stop training if the results do not improve for `--patience` epochs.

The validation part of cross-validation is never used for training.

## Evaluation rules

- Models are compared using **5-fold cross-validation** on rows where `split == dev`.
- The folds contain complete `group_id` groups. This means that similar peptide sequences are always kept together.
- The `final_test` data is used only once, at the very end of the project.

Positive AMPs are grouped based on sequence similarity using `20_regroup_positives.py` with a threshold of 0.6.

This means that peptides with at least 60% sequence identity always have the same `group_id`.

The script `19_data_audit.py` checks the data. It looks at the maximum sequence similarity between validation or test peptides and training peptides. It also checks data composition, data origin and UMAP plots.

## Main columns in `master_table.csv`

| Column | Meaning |
|---|---|
| `sequence` | Peptide sequence |
| `label` | 1 = AMP, 0 = non-AMP |
| `group_id` | Group assigned to the peptide |
| `split` | `dev` or `final_test` |

### Module 1: AMP prediction

- `amp_set_1to1` – contains strong AMPs and negative examples with the same sequence lengths.
- `amp_set_matched` – a more difficult dataset. Negative examples also have similar charge, hydrophobicity and K+R values to the AMPs.
- For both columns, 1 means that the row belongs to the dataset.
- `Strong_AMP` – 1 means MIC is 32 ug/ml or lower against at least one organism. 0 means that MIC is available but higher than 32 ug/ml. This column is used to compare strong and weak AMPs.

### Module 2: HC50 prediction

- `HC50_human_log10` – HC50 values for human red blood cells, including value ranges.
- `HC50_human_exact_log10` – exact HC50 values only.
- `Toxic_human` – 1 means HC50 is below 100 ug/ml on human red blood cells.

### Module 3: Activity prediction

The following columns use the same rule: 1 means MIC is 32 ug/ml or lower, and 0 means it is higher.

- `Active_Gram_pos` – activity against Gram-positive bacteria.
- `Active_Gram_neg` – activity against Gram-negative bacteria.
- `Active_fungal` – activity against fungi.
- `Antifungal_Calbicans` – activity against *C. albicans*.
- `MIC_best_log10` – the lowest MIC value for a peptide, stored as a number.

## Project files

### Data preparation

- `01` to `11` – scripts for preparing the data:
  - `01–05` – positive examples
  - `06–08` – negative examples
  - `09` – labels
  - `10` – master table
  - `11` – unit check
- `20_regroup_positives.py` – groups positive examples based on sequence similarity. It runs between scripts `09` and `10`.

### Models and embeddings

- `12`, `13`, `15` – baseline models using simple features and embeddings, they use older labels
- `14_embed_esm2.py` – creates ESM-2 embeddings
- `16_train.py` – an earlier experiment with a neural network that has three outputs
- `17_modules.py` – runs the three prediction modules using frozen embeddings
- `17b_hybrid.py` – compares handcrafted features, ESM-2 embeddings and their hybrid (ESM-2 + 24 handcrafted features) with cross-validation
- `18_finetune.py` – fine-tunes the ESM-2 model

### HC50 experiments

- `21_hc50_intervals.py` – handles HC50 ranges correctly, including values such as `>200`
- `22_embed_hc50.py` – prepares embeddings for HC50
- `23_hc50_experiments.py` – HC50 experiments, including additional Hemolytik peptides used for training

### Other experiments and evaluation

- `24_fungal_experiments.py` – a separate experiment for fungal activity. It also uses the 650M model
- `25_length_ks.py` – uses the Kolmogorov-Smirnov test to compare sequence length distributions: positive vs. negative examples and development vs test data
- `26_final_test.py` – evaluates the final model on the frozen test set and calculates bootstrap confidence intervals. Without arguments, it only performs a test run and does not read the test data. The real evaluation requires `--final` and can only be performed once
- `27_compared_models_cv.py` – cross-validation of the compared models on the development set
- `19_data_audit.py` – checks the data used in module 1, including composition, origin, sequence identity and UMAP

### Comparison with other tools

- `benchmark.py` – compares the model with other AMP predictors on the test sequences. `python benchmark.py --export` writes the test sequences (FASTA and csv), which can be given to the other tools. Then `--predictions "name=file.csv" ...` calculates the metrics with bootstrap confidence intervals. The model of this study is added only after the final evaluation (`26_final_test.py --final`), or use `--tools-only`
- `benchmark_convert.py` – converts the output table of another tool to the format used by `benchmark.py`
- `ampgram_score.R` – scores the sequences with AmpGram (R package)

### Prediction of new peptides

- `amp_core.py` – shared functions: sequence check, handcrafted features, ESM-2 embedding
- `train_final.py` – trains the final models on the development set
- `predict.py` – command-line predictions
- `app.py` – web app (Streamlit)
- `.streamlit/config.toml` – theme of the app

### Other files

- `config.py` – contains paths and project settings
- `utils.py` and `evaluation.py` – contain functions used by other scripts
- `plot_style.py` – common style of the figures
- `compare_thresholds.py` – compares 40%, 50% and 60% filters for negative examples
- `check_examples.py` – shows the original measurements used for selected labels
- `check_hc50_mic32.py` – counts HC50 and MIC values and creates plots
