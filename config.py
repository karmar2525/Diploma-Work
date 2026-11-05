from pathlib import Path
# project paths and settings

# input databases
data_dir = Path(__file__).parent / "Bazy Danych"

# output folder
out_dir = Path(__file__).parent / "amp_preprocessing"

# accepted amino acids
standard_aa = set("ACDEFGHIKLMNPQRSTVWY")

# peptide length limits
len_min = 5
len_max = 100

# short peptides need mic or hc50 data
# cd-hit skips them, causing micro-clusters
short_len_max = 10

# positive databases
positive_files = {
    "APD6":   "apd6_natural.fasta",
    "DRAMP":  "dramp_natural.fasta",
    "DBAASP": "dbaasp_sequences.csv",
    "CAMPR4": "CAMP.csv",
}

# most reliable positive database
high_confidence_db = "APD6"

# dbaasp activity files
dbaasp_mic_file = "dbaasp_mic.csv"
dbaasp_hc50_file = "dbaasp_hc50.csv"

# negative database
negative_files = {
    "cytoplasm": "uniprot_cytoplasm.fasta",
}

# cd-hit-2d identity threshold for negatives
neg_identity = 0.6

# activity threshold for strong amp and c. albicans
mic_active_ugml = 32.0
antifungal_mic_ugml = mic_active_ugml

# old binary toxicity threshold; not used by the hc50 module
toxic_hc50_ugml = 100.0

# fraction of hc50 values trimmed at each end
hc50_trim = 0.0

# length-matched negatives per strong amp
amp_neg_ratios = (1,)

# match harder negatives by charge and hydrophobicity
matched_negative_features = ["charge_net", "gravy", "frac_KR"]

# esm-2 model for embeddings
# alternatives: 35m, 150m and 650m
esm_model_name = "facebook/esm2_t12_35M_UR50D"
embed_batch_size = 64

# fraction reserved for the frozen test set
test_fraction = 0.20

random_seed = 42

# group similar positives to prevent leakage between folds and splits
group_identity = 0.6
