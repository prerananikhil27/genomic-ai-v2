import streamlit as st
import sys
import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="Genomic AI classifier",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
/* 1. Animated Multi-Tone Blue Scientific Background */
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes floatOrb {
    0%, 100% { transform: translate(0px, 0px) scale(1); }
    50% { transform: translate(-25px, 20px) scale(1.06); }
}

.stApp {
    background: linear-gradient(-45deg, #E0F2FE, #DBEAFE, #E0E7FF, #CCFBF1, #EFF6FF);
    background-size: 400% 400%;
    animation: gradientShift 14s ease infinite;
    color: #0F172A;
}

/* 2. Floating Animated Molecular Glow Orbs */
.stApp::before, .stApp::after {
    content: "";
    position: fixed;
    border-radius: 50%;
    filter: blur(55px);
    z-index: 0;
    pointer-events: none;
    animation: floatOrb 9s ease-in-out infinite;
}

.stApp::before {
    width: 340px;
    height: 340px;
    top: 8%;
    right: 6%;
    background: radial-gradient(circle, rgba(2, 132, 199, 0.35), rgba(56, 189, 248, 0.08));
}

.stApp::after {
    width: 280px;
    height: 280px;
    bottom: 10%;
    right: 18%;
    background: radial-gradient(circle, rgba(79, 70, 229, 0.25), rgba(14, 165, 233, 0.06));
    animation-delay: -4.5s;
}

/* Keep main content above background orbs */
.main .block-container {
    position: relative;
    z-index: 1;
}

/* 3. Crisp Dark Navy Text */
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp span {
    color: #0F172A !important;
}

/* Transparent Top Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* 4. Frosted Glass Metric Cards */
div[data-testid="stMetric"] {
    background-color: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(2, 132, 199, 0.25);
    padding: 16px;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    transition: transform 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
}

/* Fix "Gene ..." text cutoff */
div[data-testid="stMetricValue"] {
    font-size: 1.75rem !important;
    color: #0369A1 !important;
    font-weight: 700 !important;
}

/* 5. Vibrant Royal-to-Sky Blue Button */
div.stButton > button:first-child {
    background: linear-gradient(90deg, #1D4ED8 0%, #0284C7 100%) !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.4rem;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(29, 78, 216, 0.3);
    transition: all 0.25s ease;
}

div.stButton > button:first-child:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(2, 132, 199, 0.45);
}

div.stButton > button:first-child p, div.stButton > button:first-child span {
    color: #FFFFFF !important;
}

/* 6. Frosted Input Boxes */
section[data-testid="stFileUploaderDropzone"], textarea {
    background-color: rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(2, 132, 199, 0.28) !important;
    border-radius: 10px !important;
    color: #0F172A !important;
}
</style>
""", unsafe_allow_html=True)
/* Deep Blue Pill Button matching reference */
div.stButton > button:first-child {
    background-color: #0369A1 !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.4rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    box-shadow: 0 4px 12px rgba(3, 105, 161, 0.25);
}

div.stButton > button:first-child p, div.stButton > button:first-child span {
    color: #FFFFFF !important;
}

/* Light glass input boxes */
section[data-testid="stFileUploaderDropzone"], textarea {
    background-color: rgba(255, 255, 255, 0.88) !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    color: #0F172A !important;
}
</style>
""", unsafe_allow_html=True)

BASE_MODEL = "zhihan1996/DNABERT-2-117M"

BASE_MODEL = "zhihan1996/DNABERT-2-117M"
REPO_ID = "prerananikhil/genomic-ai-v2"
MODEL_DIR = Path("model/final")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

for fname in ["genomic_ai.pt", "tokenizer.json", "tokenizer_config.json", "metadata.json"]:
    hf_hub_download(
        repo_id=REPO_ID,
        filename=f"final/{fname}",
        local_dir="model",
    )

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GenomicClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out[0])
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)

@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    enc = AutoModel.from_pretrained(BASE_MODEL, trust_remote_code=True)
    for mod_name, mod in list(sys.modules.items()):
        if "bert_layers" in mod_name and hasattr(mod, "flash_attn_qkvpacked_func"):
            mod.flash_attn_qkvpacked_func = None
    for m in enc.modules():
        if hasattr(m, "flash_attn_qkvpacked_func"):
            m.flash_attn_qkvpacked_func = None
    net = GenomicClassifier(enc)
    net.load_state_dict(torch.load(MODEL_DIR / "genomic_ai.pt", map_location=DEVICE))
    net.to(DEVICE).eval()
    return tok, net

def predict_seq(seq, tok, net):
    z = tok(seq, return_tensors="pt", truncation=True, max_length=512, return_token_type_ids=False)
    z = {k: v.to(DEVICE) for k, v in z.items()}
    with torch.no_grad():
        return torch.sigmoid(net(**z)).item()

# --- SIDEBAR ---
with st.sidebar:
    st.header("🧬 About This Tool")
    st.write(
        "This research prototype uses a fine-tuned **DNABERT-2-117M** transformer "
        "to classify DNA sequences into **Gene Regions** versus **Intergenic Regions**."
    )
    st.subheader("📋 Input Guidelines")
    st.markdown(
        "- **Minimum length:** 50 bp\n"
        "- **Allowed bases:** `A`, `T`, `G`, `C`\n"
        "- **Formats:** Raw text or `.fa` / `.fasta` / `.fna` / `.txt`"
    )
    st.subheader("🧪 Quick Sample Presets")
    sample_choice = st.selectbox(
        "Load a sample sequence:",
        [
            "None (Enter manually or upload)",
            "Sample 1: Coding-like GC-rich sequence",
            "Sample 2: AT-rich intergenic-like sequence",
            "Sample 3: Long sequence (Sliding-window demo)"
        ]
    )

SAMPLES = {
    "Sample 1: Coding-like GC-rich sequence": (
        "ATGGCGCTGAAGCTGCTGGTGGCCCTGGTGCTGCTGCTGGGCGCGGCCGCGGCCGGCGAG"
        "CGCGCCCTGGAGCTGCAGCGCGAGCTGGAGGAGCTGCGCGAGCGCCTGGAGGAGCTGCGC"
        "GAGCGCCTGGAGGAGCTGCGCGAGCGCCTGGAGGAGCTGCGCGAGCGCCTGGAGTGA"
    ),
    "Sample 2: AT-rich intergenic-like sequence": (
        "AATATTTATATAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATA"
        "TAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATATAAATATTTA"
        "TATTAAATATTTATATAAATATTTATATTAAATATTTATATAAATATTTATATTAA"
    ),
    "Sample 3: Long sequence (Sliding-window demo)": (
        "ATGGCGCTGAAGCTGCTGGTGGCCCTGGTGCTGCTGCTGGGCGCGGCCGCGGCCGGCGAG"
        "CGCGCCCTGGAGCTGCAGCGCGAGCTGGAGGAGCTGCGCGAGCGCCTGGAGGAGCTGCGC"
        "AATATTTATATAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATA"
        "TAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATATAAATATTTA"
        "ATGGCGCTGAAGCTGCTGGTGGCCCTGGTGCTGCTGCTGGGCGCGGCCGCGGCCGGCGAG"
        "CGCGCCCTGGAGCTGCAGCGCGAGCTGGAGGAGCTGCGCGAGCGCCTGGAGGAGCTGCGC"
        "AATATTTATATAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATA"
        "TAAATATTTATATTAAATATTTATATAAATATTTATATTAAATATTTATATAAATATTTA"
        "ATGGCGCTGAAGCTGCTGGTGGCCCTGGTGCTGCTGCTGGGCGCGGCCGCGGCCGGCGAG"
        "CGCGCCCTGGAGCTGCAGCGCGAGCTGGAGGAGCTGCGCGAGCGCCTGGAGGAGCTGCGC"
    )
}

# --- MAIN UI ---
st.title("🧬 Genomic AI Assistant")
st.caption("DNABERT-2 research prototype: Gene-region vs. Intergenic classification & sequence diagnostics")

tok, net = load_model()

col_in1, col_in2 = st.columns([1, 2])
with col_in1:
    uploaded = st.file_uploader("Upload FASTA / TXT", type=["fa", "fasta", "fna", "txt"])

default_text = SAMPLES.get(sample_choice, "")
with col_in2:
    seq_input = st.text_area("Or paste DNA sequence (or select a preset from the sidebar)", value=default_text, height=150)

seq = seq_input
if uploaded is not None:
    raw = uploaded.read().decode("utf-8")
    seq = "".join(x.strip() for x in raw.splitlines() if x.strip() and not x.startswith(">"))

if st.button("🔬 Analyze DNA", type="primary"):
    seq = "".join(seq.upper().split())
    if len(seq) < 50:
        st.error("Sequence must contain at least 50 bases.")
    elif set(seq) - set("ATGC"):
        st.error("Only A, T, G, and C bases are accepted.")
    else:
        p = predict_seq(seq, tok, net)
        label = "Gene Region" if p >= 0.5 else "Intergenic Region"
        confidence = p if p >= 0.5 else (1 - p)
        gc_content = ((seq.count("G") + seq.count("C")) / len(seq)) * 100

        st.divider()
        st.subheader("📊 Analysis Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction", label)
        m2.metric("Confidence", f"{confidence * 100:.1f}%")
        m3.metric("Sequence Length", f"{len(seq):,} bp")
        m4.metric("GC Content", f"{gc_content:.1f}%")

        st.write("**Prediction Confidence**")
        st.progress(float(confidence))

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("🧪 Base Composition")
            base_counts = {
                "Adenine (A)": seq.count("A"),
                "Thymine (T)": seq.count("T"),
                "Guanine (G)": seq.count("G"),
                "Cytosine (C)": seq.count("C"),
            }
            st.bar_chart(base_counts)

        with c_right:
            st.subheader("📈 Probability Breakdown")
            st.write(f"- **Gene Region Probability:** `{p * 100:.2f}%`")
            st.write(f"- **Intergenic Region Probability:** `{(1 - p) * 100:.2f}%`")
            st.info(
                "Higher GC content is often associated with coding/gene-rich regions, "
                "whereas AT-rich stretches frequently occur in intergenic regions."
            )

        # --- SLIDING-WINDOW ANALYSIS FOR LONGER SEQUENCES ---
        if len(seq) >= 250:
            st.divider()
            st.subheader("🔍 Sliding-Window Gene Probability Profile")
            st.caption("Tracks how Gene Region probability changes across 150 bp windows (step size: 75 bp).")
            win_size, step = 150, 75
            window_scores = {}
            for start in range(0, len(seq) - win_size + 1, step):
                sub_seq = seq[start : start + win_size]
                window_scores[f"{start+1}-{start+win_size} bp"] = round(predict_seq(sub_seq, tok, net), 4)
            st.line_chart(window_scores)

        # --- DOWNLOADABLE REPORT ---
        report_text = (
            f"Genomic AI Assistant - Analysis Report\n"
            f"======================================\n"
            f"Prediction: {label}\n"
            f"Confidence: {confidence * 100:.2f}%\n"
            f"Gene Probability: {p * 100:.2f}%\n"
            f"Intergenic Probability: {(1 - p) * 100:.2f}%\n"
            f"Sequence Length: {len(seq)} bp\n"
            f"GC Content: {gc_content:.2f}%\n"
            f"Base Counts: A={seq.count('A')}, T={seq.count('T')}, G={seq.count('G')}, C={seq.count('C')}\n"
        )
        st.download_button(
            label="📥 Download Analysis Report (.txt)",
            data=report_text,
            file_name="genomic_analysis_report.txt",
            mime="text/plain"
        )
