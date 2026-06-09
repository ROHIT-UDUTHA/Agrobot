"""
AgroBot — AI-Powered Plant Disease Detection
A premium Streamlit application for diagnosing plant leaf diseases
using deep learning with Grad-CAM visual explanations.
"""

import streamlit as st
import numpy as np
from PIL import Image
import os
import io

# ── Page Configuration (must be first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="AgroBot - Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Project imports ───────────────────────────────────────────────────────────
from config import DISEASE_INFO, MODEL_PATH, CLASS_LABELS_PATH, IMG_SIZE

# ═══════════════════════════════════════════════════════════════════════════════
# PREMIUM CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
/* ── Google Font ────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ─────────────────────────────────────────────────────── */
:root {
    --emerald:        #10B981;
    --emerald-light:  #34D399;
    --emerald-dark:   #059669;
    --emerald-glow:   rgba(16,185,129,.25);
    --red:            #EF4444;
    --red-light:      #F87171;
    --amber:          #F59E0B;
    --amber-light:    #FBBF24;
    --bg-primary:     #0F1117;
    --bg-secondary:   #161B22;
    --bg-card:        rgba(22,27,34,.65);
    --bg-glass:       rgba(255,255,255,.04);
    --border-glass:   rgba(255,255,255,.08);
    --text-primary:   #E6EDF3;
    --text-secondary: #8B949E;
    --text-muted:     #6E7681;
    --radius:         16px;
    --radius-sm:      10px;
    --shadow:         0 8px 32px rgba(0,0,0,.35);
    --shadow-glow:    0 0 30px var(--emerald-glow);
    --transition:     all .3s cubic-bezier(.4,0,.2,1);
}

/* ── Global Overrides ───────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    font-family: 'Outfit', sans-serif !important;
    background: linear-gradient(160deg, #0F1117 0%, #0D1117 40%, #111820 100%) !important;
    color: var(--text-primary) !important;
}

/* hide Streamlit branding */
#MainMenu, footer, header {visibility: hidden;}

/* ── Sidebar ────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1117 0%, #161B22 100%) !important;
    border-right: 1px solid var(--border-glass) !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--text-primary) !important;
}

/* ── Glass Card ─────────────────────────────────────────────────────────── */
.glass-card {
    background: var(--bg-glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-glass);
    border-radius: var(--radius);
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow);
    transition: var(--transition);
}
.glass-card:hover {
    border-color: rgba(16,185,129,.2);
    box-shadow: var(--shadow), var(--shadow-glow);
    transform: translateY(-2px);
}

/* ── Hero Section ───────────────────────────────────────────────────────── */
.hero-title {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--emerald-light), var(--emerald), #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: .2rem;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero-subtitle {
    font-size: 1.35rem;
    font-weight: 400;
    color: var(--text-secondary);
    margin-bottom: 1.5rem;
}
.hero-desc {
    font-size: 1rem;
    color: var(--text-muted);
    max-width: 720px;
    line-height: 1.7;
}

/* ── Upload Area ────────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--bg-glass) !important;
    border: 2px dashed rgba(16,185,129,.3) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
    transition: var(--transition) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--emerald) !important;
    box-shadow: 0 0 20px rgba(16,185,129,.12) !important;
}

/* ── Buttons ────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--emerald-dark), var(--emerald)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    padding: .75rem 2.5rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1.05rem !important;
    letter-spacing: .3px;
    transition: var(--transition) !important;
    box-shadow: 0 4px 14px rgba(16,185,129,.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(16,185,129,.45) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Metric Card ────────────────────────────────────────────────────────── */
.metric-card {
    background: var(--bg-glass);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-glass);
    border-radius: var(--radius);
    padding: 1.5rem;
    text-align: center;
    transition: var(--transition);
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: var(--shadow);
}
.metric-card.healthy  { border-left: 4px solid var(--emerald); }
.metric-card.diseased { border-left: 4px solid var(--red); }

.metric-label {
    font-size: .85rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: .5rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
}
.metric-value.healthy  { color: var(--emerald-light); }
.metric-value.diseased { color: var(--red-light); }

/* ── Confidence Bar ─────────────────────────────────────────────────────── */
.confidence-bar-bg {
    background: rgba(255,255,255,.06);
    border-radius: 12px;
    height: 28px;
    overflow: hidden;
    margin: .5rem 0;
    position: relative;
}
.confidence-bar-fill {
    height: 100%;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 12px;
    font-size: .8rem;
    font-weight: 600;
    color: #fff;
    transition: width .8s cubic-bezier(.4,0,.2,1);
}
.confidence-bar-fill.healthy {
    background: linear-gradient(90deg, var(--emerald-dark), var(--emerald-light));
}
.confidence-bar-fill.diseased {
    background: linear-gradient(90deg, #DC2626, var(--amber));
}

/* ── Top Predictions Mini Bars ──────────────────────────────────────────── */
.pred-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 8px 0;
}
.pred-label {
    min-width: 200px;
    font-size: .88rem;
    color: var(--text-secondary);
    text-align: right;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.pred-bar-bg {
    flex: 1;
    background: rgba(255,255,255,.05);
    border-radius: 8px;
    height: 20px;
    overflow: hidden;
}
.pred-bar-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, var(--emerald-dark), var(--emerald-light));
    transition: width .6s ease;
}
.pred-pct {
    min-width: 55px;
    font-size: .85rem;
    font-weight: 600;
    color: var(--text-primary);
}

/* ── Disease Info Sections ──────────────────────────────────────────────── */
.info-section {
    background: var(--bg-glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: var(--radius-sm);
    padding: 1.2rem 1.5rem;
    margin-bottom: .75rem;
    transition: var(--transition);
}
.info-section:hover {
    border-color: rgba(16,185,129,.18);
    background: rgba(255,255,255,.06);
}
.info-section-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--emerald-light);
    margin-bottom: .4rem;
}
.info-section-body {
    font-size: .93rem;
    color: var(--text-secondary);
    line-height: 1.65;
}

/* ── Image containers ───────────────────────────────────────────────────── */
.img-container {
    border-radius: var(--radius);
    overflow: hidden;
    border: 1px solid var(--border-glass);
    box-shadow: var(--shadow);
}

/* ── Expander tweaks ────────────────────────────────────────────────────── */
details {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Divider ────────────────────────────────────────────────────────────── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-glass), transparent);
    margin: 2rem 0;
}

/* ── Footer ─────────────────────────────────────────────────────────────── */
.footer-text {
    text-align: center;
    color: var(--text-muted);
    font-size: .82rem;
    padding: 2rem 0 1rem;
    line-height: 1.6;
}

/* ── Animated pulse dot ─────────────────────────────────────────────────── */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%      { opacity: .4; }
}
.pulse-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 8px;
    animation: pulse 2s ease-in-out infinite;
}
.pulse-dot.green { background: var(--emerald); }
.pulse-dot.red   { background: var(--red); }

/* ── Fade-in animation ──────────────────────────────────────────────────── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-in {
    animation: fadeInUp .6s ease-out forwards;
}
.fade-in-delay {
    animation: fadeInUp .6s ease-out .2s forwards;
    opacity: 0;
}
.fade-in-delay-2 {
    animation: fadeInUp .6s ease-out .4s forwards;
    opacity: 0;
}

/* ── Scrollbar ──────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb {
    background: var(--text-muted);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: var(--text-secondary); }

/* ── Sidebar logo area ──────────────────────────────────────────────────── */
.sidebar-logo {
    text-align: center;
    padding: 1rem 0 .5rem;
}
.sidebar-logo span {
    font-size: 3rem;
}
.sidebar-title {
    text-align: center;
    font-size: 1.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--emerald-light), var(--emerald));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: .25rem;
}
.sidebar-tagline {
    text-align: center;
    color: var(--text-muted);
    font-size: .85rem;
    margin-bottom: 1.5rem;
}

/* ── Warning badge ──────────────────────────────────────────────────────── */
.warning-badge {
    background: rgba(245,158,11,.08);
    border: 1px solid rgba(245,158,11,.2);
    border-radius: var(--radius-sm);
    padding: .85rem 1rem;
    font-size: .82rem;
    color: var(--amber-light);
    line-height: 1.55;
}

/* Streamlit image rounding */
[data-testid="stImage"] img {
    border-radius: var(--radius-sm);
}

/* Status badge */
.status-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .5px;
    text-transform: uppercase;
}
.status-badge.healthy {
    background: rgba(16,185,129,.12);
    color: var(--emerald-light);
    border: 1px solid rgba(16,185,129,.25);
}
.status-badge.diseased {
    background: rgba(239,68,68,.12);
    color: var(--red-light);
    border: 1px solid rgba(239,68,68,.25);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _confidence_bar(pct: float, status: str) -> str:
    """Return HTML for a styled confidence progress bar."""
    cls = "healthy" if status == "Healthy" else "diseased"
    return f"""
    <div class="confidence-bar-bg">
        <div class="confidence-bar-fill {cls}" style="width:{pct:.1f}%">
            {pct:.1f}%
        </div>
    </div>
    """


def _pred_bars_html(top_preds: list) -> str:
    """Return HTML for horizontal mini-bars showing top predictions.
    Accepts list of dicts with 'class' and 'score' keys (score is already %).
    """
    rows = ""
    for entry in top_preds:
        label = entry["class"]
        pct = entry["score"]  # already a percentage
        rows += f"""
        <div class="pred-row">
            <span class="pred-label">{label.replace('_', ' ').title()}</span>
            <div class="pred-bar-bg">
                <div class="pred-bar-fill" style="width:{pct:.1f}%"></div>
            </div>
            <span class="pred-pct">{pct:.1f}%</span>
        </div>
        """
    return f'<div style="margin:1rem 0">{rows}</div>'


def _disease_info_section(emoji: str, title: str, body: str, color: str = "var(--emerald-light)") -> str:
    """Return HTML for one disease-info panel."""
    return f"""
    <div class="info-section">
        <div class="info-section-title" style="color:{color}">{emoji} {title}</div>
        <div class="info-section-body">{body}</div>
    </div>
    """


def _status_color(status: str) -> str:
    return "var(--emerald-light)" if status == "Healthy" else "var(--red-light)"


def _status_class(status: str) -> str:
    return "healthy" if status == "Healthy" else "diseased"


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING (cached)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model and class labels via predict.py helpers."""
    from predict import load_model_and_labels
    model, labels = load_model_and_labels()
    return model, labels


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-logo"><span>🌿</span></div>
        <div class="sidebar-title">AgroBot</div>
        <div class="sidebar-tagline">Plant Disease Detection</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("### 📖 How to Use")
    st.markdown(
        """
        1. **Upload** a photo of a plant leaf  
        2. Click **🔬 Analyze Leaf**  
        3. View the diagnosis & Grad-CAM heatmap  
        4. Read treatment recommendations  
        """
    )

    st.markdown("---")

    st.markdown("### 🌱 Supported Plants")
    cols = st.columns(2)
    plants = [("🍎", "Apple"), ("🌽", "Corn"), ("🥔", "Potato"), ("🍅", "Tomato")]
    for i, (emoji, name) in enumerate(plants):
        with cols[i % 2]:
            st.markdown(
                f"""
                <div class="metric-card" style="margin-bottom:.75rem;padding:.75rem">
                    <div style="font-size:1.4rem">{emoji}</div>
                    <div style="font-size:.85rem;color:var(--text-secondary);margin-top:.25rem">{name}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    st.markdown(
        """
        <div class="warning-badge">
            ⚠️ <strong>Small Dataset Notice</strong><br>
            This model was trained on a small dataset (~1,098 images).
            Predictions should always be verified by an agricultural expert
            before taking any action.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="text-align:center;color:var(--text-muted);font-size:.78rem;padding:1rem 0">
            Built with ❤️ using Streamlit<br>
            Powered by EfficientNet &amp; Grad-CAM<br>
            © 2026 AgroBot
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN AREA — Hero Section
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="fade-in" style="margin-bottom:.5rem">
        <div class="hero-title">AgroBot 🌿</div>
    </div>
    <div class="fade-in-delay">
        <div class="hero-subtitle">AI-Powered Plant Disease Detection</div>
    </div>
    <div class="fade-in-delay-2">
        <div class="hero-desc">
            Upload a photo of a plant leaf and let our deep-learning model identify
            potential diseases instantly. Get visual explanations through Grad-CAM
            heatmaps and actionable treatment recommendations — all in seconds.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UPLOAD SECTION
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("### 📤 Upload a Leaf Image")
uploaded_file = st.file_uploader(
    "Drag & drop or browse — JPG / PNG supported",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("❌ The uploaded file is not a valid image. Please upload a JPG or PNG file.")
        st.stop()

    # Show a small preview
    with st.columns([1, 2, 1])[1]:
        st.image(image, caption="Uploaded Leaf", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Center the analyze button
    _left, btn_col, _right = st.columns([2, 1, 2])
    with btn_col:
        analyze_clicked = st.button("🔬  Analyze Leaf", use_container_width=True)

    # ── Run Analysis ──────────────────────────────────────────────────────────
    if analyze_clicked:
        # Check model exists
        if not os.path.isfile(MODEL_PATH):
            st.error(
                "⚠️ **Model not found!**  \n"
                f"Expected at `{MODEL_PATH}`.  \n\n"
                "Please train the model first by running:\n"
                "```bash\npython train.py\n```"
            )
            st.stop()

        if not os.path.isfile(CLASS_LABELS_PATH):
            st.error(
                "⚠️ **Class labels file not found!**  \n"
                f"Expected at `{CLASS_LABELS_PATH}`.  \n\n"
                "This file is generated during training. Please train the model first."
            )
            st.stop()

        # Load model
        with st.spinner(""):
            st.markdown(
                """
                <div style="text-align:center;padding:1rem 0">
                    <span class="pulse-dot green"></span>
                    <span style="color:var(--emerald-light);font-weight:500">Loading model…</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            try:
                model, labels = load_model()
            except Exception as e:
                st.error(f"❌ Failed to load model: {e}")
                st.stop()

        # Run inference
        with st.spinner(""):
            st.markdown(
                """
                <div style="text-align:center;padding:.5rem 0">
                    <span class="pulse-dot green"></span>
                    <span style="color:var(--emerald-light);font-weight:500">Analyzing leaf…</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            try:
                from predict import predict_with_gradcam
                import tempfile

                # predict.py expects a file path, so save uploaded image to temp file
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    image.save(tmp, format="JPEG")
                    tmp_path = tmp.name

                # predict_with_gradcam returns prediction + Grad-CAM overlay
                result = predict_with_gradcam(
                    tmp_path, model=model, class_labels=labels
                )

                # Clean up temp file
                os.remove(tmp_path)

            except Exception as e:
                st.error(f"❌ Inference failed: {e}")
                st.stop()

        # ── Parse results ─────────────────────────────────────────────────────
        predicted_class: str = result["prediction"]
        confidence: float = result["confidence"]  # already a percentage
        top_predictions: list = result.get("top_predictions", [])[:3]

        gradcam_overlay = result.get("gradcam_overlay", None)

        # Look up disease info
        disease_key = predicted_class.lower().strip()
        info = DISEASE_INFO.get(disease_key, None)

        status = info["status"] if info else "Unknown"
        plant = info["plant"] if info else "Unknown"
        status_cls = _status_class(status)
        status_clr = _status_color(status)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # ── Image Comparison: Original vs Grad-CAM ────────────────────────────
        st.markdown("### 🔍 Visual Analysis")
        col_orig, col_cam = st.columns(2)
        with col_orig:
            st.markdown(
                '<div class="glass-card" style="padding:1rem"><p style="text-align:center;'
                'color:var(--text-secondary);margin-bottom:.5rem;font-weight:500">📷 Original Image</p>',
                unsafe_allow_html=True,
            )
            st.image(image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_cam:
            st.markdown(
                '<div class="glass-card" style="padding:1rem"><p style="text-align:center;'
                'color:var(--text-secondary);margin-bottom:.5rem;font-weight:500">🔥 Grad-CAM Heatmap</p>',
                unsafe_allow_html=True,
            )
            if gradcam_overlay is not None:
                import cv2
                # Grad-CAM overlay is BGR from OpenCV; convert to RGB for display
                overlay_rgb = cv2.cvtColor(gradcam_overlay, cv2.COLOR_BGR2RGB)
                st.image(overlay_rgb, use_container_width=True)
            else:
                st.info("Grad-CAM visualization is not available for this prediction.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Results Card ──────────────────────────────────────────────────────
        st.markdown("### 📊 Diagnosis Results")

        st.markdown(
            f"""
            <div class="glass-card fade-in">
                <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:1rem">
                    <span class="pulse-dot {'green' if status == 'Healthy' else 'red'}"></span>
                    <span style="font-size:1.6rem;font-weight:700;color:{status_clr}">
                        {predicted_class.replace('_', ' ').title()}
                    </span>
                    <span class="status-badge {status_cls}">{status}</span>
                </div>
                <div class="metric-label">Confidence</div>
                {_confidence_bar(confidence, status)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Top 3 Predictions ─────────────────────────────────────────────────
        if top_predictions:
            st.markdown(
                f"""
                <div class="glass-card fade-in-delay">
                    <div style="font-weight:600;color:var(--text-primary);margin-bottom:.75rem">
                        🏆 Top Predictions
                    </div>
                    {_pred_bars_html(top_predictions)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Disease Information ───────────────────────────────────────────────
        if info:
            accent = "var(--emerald-light)" if status == "Healthy" else "var(--amber-light)"

            st.markdown(
                f"""
                <div style="font-size:1.25rem;font-weight:600;color:{accent};margin-bottom:1rem">
                    📋 Disease Information — {plant}
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("📝 Description", expanded=True):
                st.markdown(
                    _disease_info_section("📝", "Description", info["description"], accent),
                    unsafe_allow_html=True,
                )

            with st.expander("🩺 Symptoms"):
                st.markdown(
                    _disease_info_section("🩺", "Symptoms", info["symptoms"], accent),
                    unsafe_allow_html=True,
                )

            with st.expander("🔬 Causes"):
                st.markdown(
                    _disease_info_section("🔬", "Causes", info["causes"], accent),
                    unsafe_allow_html=True,
                )

            with st.expander("🛡️ Prevention"):
                st.markdown(
                    _disease_info_section("🛡️", "Prevention", info["prevention"], accent),
                    unsafe_allow_html=True,
                )

            with st.expander("💊 Treatment"):
                st.markdown(
                    _disease_info_section("💊", "Treatment", info["treatment"], accent),
                    unsafe_allow_html=True,
                )
        else:
            st.warning(
                f"ℹ️ No detailed disease information found for **{predicted_class}**. "
                "Please consult an agricultural expert for further diagnosis."
            )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="footer-text">
        <strong>Disclaimer:</strong> AgroBot provides AI-generated predictions for educational
        and informational purposes only. Results may not be fully accurate — especially for edge cases.
        Always consult a qualified agricultural professional before making treatment decisions.<br><br>
        🌿 AgroBot v1.0 &nbsp;·&nbsp; Powered by EfficientNetB0 &amp; Grad-CAM
    </div>
    """,
    unsafe_allow_html=True,
)
