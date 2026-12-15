# AMP prediction

The project has three main parts:

1. **AMP prediction** - checks if a peptide is an AMP or not. It also predicts whether an AMP is strong or weak.
2. **Hemolytic activity prediction (HC50)** - predicts the toxicity of peptides on human red blood cells. It uses both regression and classification.
3. **Activity prediction** - checks if peptides are active against Gram-positive bacteria, Gram-negative bacteria and fungi, including *C. albicans*.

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

Every training run starts with the original ESM-2
