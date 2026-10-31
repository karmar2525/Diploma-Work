from pathlib import Path
# all paths and constants in one place

# folder with the downloaded databases (next to the scripts)
data_dir = Path(__file__).parent / "Bazy Danych"

# results are saved here
out_dir = Path(__file__).parent / "amp_preprocessing"

# standard amino acids - sequences with other characters are dropped
standard_aa = set("ACDEFGHIKLMNPQRSTVWY")

# min and max peptide length
len_min = 5
len_max = 100

# peptides up to this length stay only if they have a mic or hc50 measurement
# cd-hit skips sequences this short so they get micro-clusters instead
short_len_max = 10

# files with the positive databases
positive_files = {
    "APD6":   "apd6_natural.fasta",
    "DRAMP":  "dramp_natural.fasta",
    "DBAASP": "dbaasp_sequences.csv",
    "CAMPR4": "CAMP.csv",
}

# apd6 is treated as the most reliable database
high_confidence_db = "APD6"

# files with activity data from dbaasp
dbaasp_mic_file = "dbaasp_mic.csv"
dbaasp_hc50_file = "dbaasp_hc50.csv"

# negatives - reviewed swiss-prot proteins located in the cytoplasm
negative_files = {
    "cytoplasm": "uniprot_cytoplasm.fasta",
}

# identity threshold for cd-hit-2d on negatives, chosen with the supervisor
neg_identity = 0.6

# a peptide with a mic up to this limit (ug/ml) against any organism counts as a strong amp
# the same limit gives the label active against c. albicans
mic_active_ugml = 32.0
antifungal_mic_ugml = mic_active_ugml

# old binary toxic label, hc50 below this (ug/ml) = toxic, the hc50 module does not use it
toxic_hc50_ugml = 100.0

# share of the hc50 values cut from each end before training the hc50 module
hc50_trim = 0.025

# negatives per strong amp in the amp module, matched by length (1 = as many as positives)
amp_neg_ratios = (1, 5)

# esm-2 model for the embeddings, the smallest one fits a laptop
# bigger ones: esm2_t12_35M_UR50D, esm2_t30_150M_UR50D, esm2_t33_650M_UR50D
esm_model_name = "facebook/esm2_t12_35M_UR50D"
embed_batch_size = 64

# share of each class kept as the frozen test set
test_fraction = 0.20

random_seed = 42