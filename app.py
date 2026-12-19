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
/* 1. Animated Multi-Color Gradient + Floating DNA Double-Helices */
@keyframes gradientShift {
    0% { background-position: 0% 50%, 0px 0px; }
    50% { background-position: 100% 50%, 0px -160px; }
    100% { background-position: 0% 50%, 0px -320px; }
}

[data-testid="stAppViewContainer"] {
    background-image: 
        url("data:image/svg+xml,%3Csvg xmlns='http://w3.org' width='360' height='320' viewBox='0 0 360 320'%3E%3Cg fill='none' stroke-linecap='round'%3E%3Cpath d='M60 0 C130 80, -10 80, 60 160 C130 240, -10 240, 60 320' stroke='%230284C7' stroke-width='3.5' stroke-opacity='0.42'/%3E%3Cpath d='M60 0 C-10 80, 130 80, 60 160 C-10 240, 130 240, 60 320' stroke='%234F46E5' stroke-width='3.5' stroke-opacity='0.42'/%3E%3Cline x1='38' y1='40' x2='82' y2='40' stroke='%230284C7' stroke-width='2.5' stroke-opacity='0.35'/%3E%3Cline x1='38' y1='120' x2='82' y2='120' stroke='%234F46E5' stroke-width='2.5' stroke-opacity='0.35'/%3E%3Cline x1='38' y1='200' x2='82' y2='200' stroke='%230284C7' stroke-width='2.5' stroke-opacity='0.35'/%3E%3Cline x1='38' y1='280' x2='82' y2='280' stroke='%234F46E5' stroke-width='2.5' stroke-opacity='0.35'/%3E%3Ccircle cx='38' cy='40' r='5' fill='%230284C7' fill-opacity='0.5'/%3E%3Ccircle cx='82' cy='40' r='5' fill='%234F46E5' fill-opacity='0.5'/%3E%3Ccircle cx='38' cy='120' r='5' fill='%234F46E5' fill-opacity='0.5'/%3E%3Ccircle cx='82' cy='120' r='5' fill='%230284C7' fill-opacity='0.5'/%3E%3Ccircle cx='38' cy='200' r='5' fill='%230284C7' fill-opacity='0.5'/%3E%3Ccircle cx='82' cy='200' r='5' fill='%234F46E5' fill-opacity='0.5'/%3E%3Ccircle cx='38' cy='280' r='5' fill='%234F46E5' fill-opacity='0.5'/%3E%3Ccircle cx='82' cy='280' r='5' fill='%230284C7' fill-opacity='0.5'/%3E%3Cpath d='M280 0 C330 80, 230 80, 280 160 C330 240, 230 240, 280 320' stroke='%230D9488' stroke-width='3' stroke-opacity='0.38'/%3E%3Cpath d='M280 0 C230 80, 330 80, 280 160 C230 240, 330 240, 280 320' stroke='%23DB2777' stroke-width='3' stroke-opacity='0.35'/%3E%3Cline x1='262' y1='40' x2='298' y2='40' stroke='%230D9488' stroke-width='2' stroke-opacity='0.32'/%3E%3Cline x1='262' y1='120' x2='298' y2='120' stroke='%23DB2777' stroke-width='2' stroke-opacity='0.32'/%3E%3Cline x1='262' y1='200' x2='298' y2='200' stroke='%230D9488' stroke-width='2' stroke-opacity='0.32'/%3E%3Cline x1='262' y1='280' x2='298' y2='280' stroke='%23DB2777' stroke-width='2' stroke-opacity='0.32'/%3E%3C/g%3E%3C/svg%3E"),
        linear-gradient(-45deg, #A5F3FC, #C7D2FE, #FBCFE8, #99F6E4, #BAE6FD);
    background-size: 360px 320px, 400% 400%;
    background-repeat: repeat, no-repeat;
    animation: gradientShift 14s linear infinite;
    color: #0F172A;
}

/* 2. Crisp Typography & Monospace DNA Box */
textarea, code, pre {
    font-family: 'Consolas', 'Courier New', monospace !important;
    letter-spacing: 1px;
    font-weight: 600 !important;
}

.stApp h1 {
    color: #0F172A !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}

.stApp h2, .stApp h3 {
    color: #0F172A !important;
    font-weight: 700 !important;
}

.stApp p, .stApp label, .stApp span {
    color: #1E293B !important;
    font-weight: 500;
}

/* Transparent Top Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* 3. Frosted Glass Metric Cards */
div[data-testid="stMetric"] {
    background-color: rgba(255, 255, 255, 0.86);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.95);
    padding: 16px;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    transition: transform 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
}

/* Make Metric Values Bold & Clear */
div[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    color: #1D4ED8 !important;
    font-weight: 800 !important;
}

/* 4. Vibrant Gradient Button */
div.stButton > button:first-child {
    background: linear-gradient(90deg, #1D4ED8 0%, #0284C7 100%) !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-weight: 700;
    box-shadow: 0 4px 14px rgba(29, 78, 216, 0.3);
}

div.stButton > button:first-child p, div.stButton > button:first-child span {
    color: #FFFFFF !important;
}

/* 5. Clean Frosted Input Boxes */
section[data-testid="stFileUploaderDropzone"], textarea {
    background-color: rgba(255, 255, 255, 0.88) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    border-radius: 12px !important;
    color: #0F172A !important;
}
color: #0F172A !important;
}
/* 6. Light Frosted Sidebar (Fixes dark background + hidden text) */
section[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #E0F2FE 0%, #E0E7FF 100%) !important;
    color: #0F172A !important;
}

/* Force ALL sidebar headings, bullets, bold text, and code tags to be dark & readable */
[data-testid="stSidebar"] * {
    color: #0F172A !important;
}

/* Style inline code badges (A, T, G, C, .fasta, .txt) as clean white pills */
[data-testid="stSidebar"] code {
    background-color: rgba(255, 255, 255, 0.9) !important;
    color: #0369A1 !important;
    border: 1px solid rgba(2, 132, 199, 0.3) !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
}

/* Style the sidebar dropdown box ("None (Enter manually or upload)") */
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid rgba(2, 132, 199, 0.4) !important;
    border-radius: 10px !important;
}
components.html("""
<script>
const parentDoc = window.parent.document;
let oldCanvas = parentDoc.getElementById('dna-bg-canvas');
if (oldCanvas) oldCanvas.remove();

const canvas = parentDoc.createElement('canvas');
canvas.id = 'dna-bg-canvas';
canvas.style.position = 'fixed';
canvas.style.top = '0';
canvas.style.left = '0';
canvas.style.width = '100vw';
canvas.style.height = '100vh';
canvas.style.pointerEvents = 'none';
canvas.style.zIndex = '0';
parentDoc.body.appendChild(canvas);

const ctx = canvas.getContext('2d');
let width = canvas.width = window.parent.innerWidth;
let height = canvas.height = window.parent.innerHeight;

window.parent.addEventListener('resize', () => {
    width = canvas.width = window.parent.innerWidth;
    height = canvas.height = window.parent.innerHeight;
});

// Detailed floating circular cells (with double membrane, nucleus, nucleolus & organelles)
const cellThemes = [
    { outer: 'rgba(2, 132, 199, 0.42)', inner: 'rgba(186, 230, 253, 0.28)', nucleus: 'rgba(3, 105, 161, 0.38)', core: 'rgba(12, 74, 110, 0.5)' },
    { outer: 'rgba(79, 70, 229, 0.38)', inner: 'rgba(199, 210, 254, 0.26)', nucleus: 'rgba(67, 56, 202, 0.35)', core: 'rgba(49, 46, 129, 0.48)' },
    { outer: 'rgba(13, 148, 136, 0.40)', inner: 'rgba(153, 246, 228, 0.26)', nucleus: 'rgba(15, 118, 110, 0.36)', core: 'rgba(17, 94, 89, 0.48)' },
    { outer: 'rgba(219, 39, 119, 0.34)', inner: 'rgba(251, 207, 232, 0.24)', nucleus: 'rgba(190, 24, 93, 0.32)', core: 'rgba(131, 24, 67, 0.45)' }
];

const cells = Array.from({ length: 12 }, (_, i) => {
    const theme = cellThemes[i % cellThemes.length];
    return {
        x: Math.random() * width,
        y: Math.random() * height,
        r: 24 + Math.random() * 28,
        vx: (Math.random() - 0.5) * 0.4,
        vy: -0.22 - Math.random() * 0.35,
        angle: Math.random() * Math.PI * 2,
        spin: (Math.random() - 0.5) * 0.008,
        theme
    };
});

function drawDetailedCells() {
    for (const c of cells) {
        c.x += c.vx + Math.sin(c.angle * 2) * 0.18;
        c.y += c.vy;
        c.angle += c.spin;

        if (c.y + c.r < 0) { c.y = height + c.r; c.x = Math.random() * width; }
        if (c.x - c.r > width) c.x = -c.r;
        if (c.x + c.r < 0) c.x = width + c.r;

        ctx.save();
        ctx.translate(c.x, c.y);
        ctx.rotate(c.angle);

        // 1. Cytoplasm & outer lipid membrane
        ctx.beginPath();
        ctx.arc(0, 0, c.r, 0, Math.PI * 2);
        ctx.fillStyle = c.theme.inner;
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = c.theme.outer;
        ctx.stroke();

        // 2. Inner membrane ring
        ctx.beginPath();
        ctx.arc(0, 0, c.r * 0.88, 0, Math.PI * 2);
        ctx.lineWidth = 1;
        ctx.strokeStyle = c.theme.outer;
        ctx.stroke();

        // 3. Nucleus + Nucleolus
        ctx.beginPath();
        ctx.arc(c.r * 0.14, -c.r * 0.08, c.r * 0.36, 0, Math.PI * 2);
        ctx.fillStyle = c.theme.nucleus;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(c.r * 0.18, -c.r * 0.06, c.r * 0.14, 0, Math.PI * 2);
        ctx.fillStyle = c.theme.core;
        ctx.fill();

        // 4. Mitochondria oval + Ribosome dots
        ctx.beginPath();
        ctx.ellipse(-c.r * 0.42, c.r * 0.25, c.r * 0.18, c.r * 0.09, 0.6, 0, Math.PI * 2);
        ctx.fillStyle = c.theme.nucleus;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(-c.r * 0.28, -c.r * 0.42, c.r * 0.07, 0, Math.PI * 2);
        ctx.arc(c.r * 0.45, c.r * 0.38, c.r * 0.06, 0, Math.PI * 2);
        ctx.fillStyle = c.theme.outer;
        ctx.fill();

        ctx.restore();
    }
}

let t = 0;
function drawHelix(xCenter, yOffset, amplitude, speed, color1, color2) {
    for (let y = -40; y < height + 40; y += 22) {
        const angle = (y + yOffset) * 0.025 + t * speed;
        const x1 = xCenter + Math.sin(angle) * amplitude;
        const x2 = xCenter - Math.sin(angle) * amplitude;

        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.strokeStyle = 'rgba(2, 132, 199, 0.28)';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(x1, y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = color1;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(x2, y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = color2;
        ctx.fill();
    }
}

function animate() {
    ctx.clearRect(0, 0, width, height);
    // Draws BOTH the floating circular cells AND the two rotating DNA helices together
    drawDetailedCells();
    drawHelix(width * 0.12, 0, 38, 0.03, 'rgba(2, 132, 199, 0.48)', 'rgba(79, 70, 229, 0.48)');
    drawHelix(width * 0.88, 120, 45, 0.025, 'rgba(13, 148, 136, 0.45)', 'rgba(219, 39, 119, 0.42)');
    t += 1;
    requestAnimationFrame(animate);
}
animate();
</script>
""", height=0)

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
