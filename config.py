from pathlib import Path

data_dir = Path(__file__).parent / "Bazy Danych"

out_dir = Path(__file__).parent / "amp_preprocessing"

standard_aa = set("ACDEFGHIKLMNPQRSTVWY")

len_min = 5
len_max = 100

short_len_max = 10

positive_files = {
    "APD6":   "apd6_natural.fasta",
    "DRAMP":  "dramp_natural.fasta",
    "DBAASP": "dbaasp_sequences.csv",
    "CAMPR4": "CAMP.csv",
}

high_confidence_db = "APD6"

dbaasp_mic_file = "dbaasp_mic.csv"
dbaasp_hc50_file = "dbaasp_hc50.csv"

negative_files = {
    "cytoplasm": "uniprot_cytoplasm.fasta",
}

neg_identity = 0.6

mic_active_ugml = 32.0
antifungal_mic_ugml = mic_active_ugml

toxic_hc50_ugml = 100.0

hc50_trim = 0.0

amp_neg_ratios = (1,)

matched_negative_features = ["charge_net", "gravy", "frac_KR"]

esm_model_name = "facebook/esm2_t12_35M_UR50D"
embed_batch_size = 64

test_fraction = 0.20

random_seed = 42

group_identity = 0.6
