import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amp_core import check_sequence, hybrid_matrix, make_esm_embedder

model_dir = Path(__file__).resolve().parent / "amp_preprocessing" / "final_model"
MODEL_FILES = {
    "AMP_score": "amp_model.joblib",
    "hemolytic_activity_score": "toxic_model.joblib",
    "antifungal_score": "antifungal_model.joblib",
}
BAR_COLORS = {"AMP_score": "#4f9a5b", "hemolytic_activity_score": "#c0392b", "antifungal_score": "#8b7355"}
COLUMN_LABELS = {
    "AMP_score": "AMP score",
    "hemolytic_activity_score": "Hemolytic activity score",
    "antifungal_score": "Antifungal score",
}
SHOW_SEQUENCE = False
EXAMPLE = (
    ">magainin2_known_AMP\nGIGKFLHSAKKFGKAFVGEIMNS\n"
    ">melittin_known_AMP\nGIGAVLKVLTTGLPALISWIKRKRQQ\n"
    ">indolicidin_known_AMP\nILPWKWPWWPWRR\n"
    ">LL37_known_AMP\nLLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES\n"
    ">ubiquitin_not_AMP\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG\n"
    ">polyAla_not_AMP\nAAAAAAAAAAAAAAA\n"
)


@st.cache_resource
def load_everything():
    embed = make_esm_embedder()
    models = {name: joblib.load(model_dir / f)["model"] for name, f in MODEL_FILES.items()}
    return embed, models


def parse_input(text):
    is_fasta = text.lstrip().startswith(">")
    names, seqs = [], []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            names.append(line[1:].split()[0] if line[1:].strip() else f"seq{len(seqs) + 1}")
            seqs.append("")
        elif is_fasta and seqs:
            seqs[-1] += line
        else:
            names.append(f"seq{len(seqs) + 1}")
            seqs.append(line)
    return names, seqs


def load_example():
    st.session_state["input_text"] = EXAMPLE


def predict(raw):
    embed, models = load_everything()
    names, seqs = parse_input(raw)

    valid_names, valid_seqs, skipped = [], [], []
    for name, seq in zip(names, seqs):
        try:
            valid_seqs.append(check_sequence(seq))
            valid_names.append(name)
        except ValueError as e:
            skipped.append(f"{name} was skipped: {e}")

    table = None
    if valid_seqs:
        X = hybrid_matrix(valid_seqs, embed)
        table = pd.DataFrame({"name": valid_names, "sequence": valid_seqs})
        for label, model in models.items():
            table[label] = model.predict_proba(X)[:, 1]
        table = table[["name", *MODEL_FILES, "sequence"]]
    return table, skipped


st.set_page_config(page_title="AMP Predictor", layout="wide")
st.markdown("<style>.block-container {max-width: 1000px;}</style>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align:center'>AMP Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center'>Peptide sequence in, three prediction scores out: "
            "antimicrobial activity, hemolytic activity against human erythrocytes and antifungal activity.</p>",
            unsafe_allow_html=True)


def on_run():
    if st.session_state.get("input_text", "").strip() or st.session_state.get("upload") is not None:
        st.session_state["collapsed"] = True


with st.expander("Input", expanded=not st.session_state.get("collapsed", False)):
    st.text_area("Paste FASTA or sequences (one per line)", height=180, key="input_text",
                 placeholder=">id1\nGIGKFLHSAKKFGKAFVGEIMNS")
    uploaded = st.file_uploader("Or upload a FASTA file", type=["fasta", "fa", "txt"], key="upload")
    st.button("Load example", on_click=load_example, use_container_width=True)
    run = st.button("Run prediction", type="primary", on_click=on_run, use_container_width=True)

if run:
    if uploaded:
        raw = uploaded.getvalue().decode("utf-8")
        used = f"file {uploaded.name}"
    else:
        raw = st.session_state.get("input_text", "")
        used = "pasted text"
    if not raw.strip():
        st.warning("Paste a sequence or upload a file first.")
    else:
        with st.spinner("Predicting..."):
            table, skipped = predict(raw)
        st.session_state["result"] = {"table": table, "skipped": skipped, "used": used}

result = st.session_state.get("result")
if result is not None:
    table, skipped = result["table"], result["skipped"]
    st.caption(f"Input: {result['used']} (open the Input box above to change it)")

    if table is not None:
        n_amp = int((table["AMP_score"] >= 0.5).sum())
        st.subheader("Results")
        st.write(f"{len(table)} sequences scored, {n_amp} predicted as AMP (score 0.5 or more).")
        st.markdown("<div style='background:#ece7dd; border-left:4px solid #8b7355; padding:0.5rem 0.8rem; "
                    "font-size:0.9rem; margin-bottom:1rem'>Hemolytic activity score: preliminary prediction module. "
                    "Antifungal score: exploratory model with limited predictive performance.</div>",
                    unsafe_allow_html=True)

        if len(table) == 1:
            row = table.iloc[0]
            c1, c2, c3 = st.columns(3)
            for column, key in zip((c1, c2, c3), MODEL_FILES):
                column.metric(COLUMN_LABELS[key], f"{row[key]:.3f}")

        config = {}
        for col in MODEL_FILES:
            try:
                config[col] = st.column_config.ProgressColumn(
                    COLUMN_LABELS[col], min_value=0.0, max_value=1.0, format="%.3f",
                    color=BAR_COLORS[col], width="medium")
            except TypeError:
                config[col] = st.column_config.ProgressColumn(
                    COLUMN_LABELS[col], min_value=0.0, max_value=1.0, format="%.3f", width="medium")
        config["name"] = st.column_config.TextColumn("Name", width="medium")
        config["sequence"] = st.column_config.TextColumn("Sequence", width="medium")
        order = ["name", *MODEL_FILES] + (["sequence"] if SHOW_SEQUENCE else [])
        height = min(35 * (len(table) + 1) + 3, 640)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     column_config=config, column_order=order, height=height)
        st.download_button("Download csv", table.round(3).to_csv(index=False), "predictions.csv")

    if skipped:
        with st.expander(f"Skipped sequences ({len(skipped)})", expanded=True):
            for message in skipped:
                st.write(message)

    st.caption("AMP score: prediction score for a potent AMP (MIC up to 32 ug/ml) against a putative non-AMP. "
               "Hemolytic activity score: high hemolytic activity on human erythrocytes (HC50 below 100 ug/ml), "
               "a preliminary prediction module (cross-validated AUROC about 0.73). "
               "Antifungal score: an exploratory model with limited predictive performance "
               "(cross-validated AUROC about 0.54, close to random). The hemolytic activity and antifungal models "
               "were trained on labeled subsets of AMPs and were not validated for arbitrary peptide sequences. "
               "Peptides from the training databases get optimistic scores.")
