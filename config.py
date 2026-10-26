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

# thresholds for the toxic and antifungal labels, in ug/ml
toxic_hc50_ugml = 100.0       # hc50 below this = toxic
antifungal_mic_ugml = 64.0    # mic up to this = active against c. albicans

# esm-2 model for the embeddings, the smallest one fits a laptop
# bigger ones: esm2_t12_35M_UR50D, esm2_t30_150M_UR50D, esm2_t33_650M_UR50D
esm_model_name = "facebook/esm2_t12_35M_UR50D"
embed_batch_size = 64

# share of each class kept as the frozen test set
test_fraction = 0.20

random_seed = 42