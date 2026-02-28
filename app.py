"""
app.py
------
AI-Powered Historical Artifact Restoration System
--------------------------------------------------
Main Streamlit application entry point.

Pipeline:
  Upload → Vision Analysis → Prompt Generation → Inpainting → 3D Model → Display

Run locally:
    streamlit run app.py

Deploy:
    Push to GitHub, connect repo to Streamlit Cloud.
    Add API keys under Settings > Secrets in the Streamlit Cloud dashboard.
"""

import io
import json
import base64

import streamlit as st
from PIL import Image
from dotenv import load_dotenv

from services.vision import analyze_image
from services.inpainting import restore_image
from services.model3d import generate_3d_model
from utils.prompt_builder import build_full_payload

# ── Load .env for local development (no-op on Streamlit Cloud) ─────────────
load_dotenv()


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Artifact Restoration AI",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS — modern dark-accent professional theme
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .hero-banner h1 {
        font-size: 2.4rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        color: #94a3b8;
        font-size: 1.05rem;
        margin: 0;
    }
    .hero-banner .accent {
        color: #60a5fa;
    }

    /* ── Step badge ── */
    .step-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(90deg, #1e3a5f, #1e40af);
        color: #bfdbfe;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 4px 14px;
        border-radius: 20px;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(96,165,250,0.3);
    }

    /* ── Section card ── */
    .section-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }

    /* ── Metric chip ── */
    .metric-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 1rem;
    }
    .metric-chip {
        background: rgba(96,165,250,0.1);
        border: 1px solid rgba(96,165,250,0.25);
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 0.82rem;
        color: #93c5fd;
    }
    .metric-chip span {
        color: #e2e8f0;
        font-weight: 600;
    }

    /* ── Status pill ── */
    .status-success {
        display: inline-block;
        background: rgba(34,197,94,0.15);
        border: 1px solid rgba(34,197,94,0.35);
        color: #86efac;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 3px 12px;
        border-radius: 20px;
    }

    /* ── Image label ── */
    .img-label {
        text-align: center;
        color: #64748b;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-top: 8px;
    }

    /* ── Divider ── */
    .fancy-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(96,165,250,0.4), transparent);
        margin: 2rem 0;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: #0d1117;
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    /* ── JSON block ── */
    .json-container {
        background: #0d1117;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        overflow: hidden;
    }

    /* ── GLB viewer ── */
    .viewer-wrapper {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
        background: #0a0a0f;
    }

    /* ── Upload zone ── */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(96,165,250,0.3) !important;
        border-radius: 12px !important;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(96,165,250,0.6) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def pil_to_b64(image: Image.Image, fmt: str = "PNG") -> str:
    """Convert a PIL image to a base-64 encoded string for embedding in HTML."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def render_glb_viewer(glb_url: str, height: int = 420) -> None:
    """
    Embed a <model-viewer> web component to display a .glb 3-D model.
    model-viewer is loaded from the official CDN — no extra dependencies needed.
    """
    html = f"""
    <div class="viewer-wrapper">
      <script type="module"
        src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.4.0/model-viewer.min.js">
      </script>
      <model-viewer
        src="{glb_url}"
        alt="Restored 3D artifact model"
        auto-rotate
        camera-controls
        environment-image="neutral"
        shadow-intensity="1"
        exposure="0.9"
        style="width:100%; height:{height}px; background:#0a0a0f; border-radius:12px;"
        loading="eager">
        <div slot="progress-bar" style="
          position:absolute; bottom:0; left:0; right:0;
          height:3px; background:rgba(96,165,250,0.5);">
        </div>
      </model-viewer>
    </div>
    """
    st.components.v1.html(html, height=height + 10)


# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("**Pipeline Steps**")
    show_raw_json = st.toggle("Show raw Vision JSON", value=True)
    show_payload  = st.toggle("Show inpainting payload", value=False)
    auto_run      = st.toggle("Auto-run on upload", value=True)

    st.markdown("---")
    st.markdown("**About**")
    st.markdown(
        """
        This system simulates a full AI restoration pipeline:

        1. 🔍 **Vision API** — analyses damage & material
        2. ✍️ **Prompt Builder** — crafts restoration prompt
        3. 🎨 **Nano Banana** — AI inpainting restoration
        4. 🧊 **Meshy** — photogrammetry-style 3D generation

        > All API calls are **mocked** — swap in real keys to activate.
        """,
        unsafe_allow_html=False,
    )

    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>Built with Streamlit · Mock APIs enabled</small>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  HERO BANNER
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="hero-banner">
      <h1>🏺 <span class="accent">AI Artifact Restoration</span> System</h1>
      <p>Upload a damaged historical artifact — our AI pipeline restores it and generates a 3-D model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
#  FILE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="step-badge">📤 Step 1 — Upload Artifact Image</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Drop an image of a historical artifact (JPG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded_file is None:
    # Friendly placeholder when nothing is uploaded yet
    st.info(
        "👆 Upload a photograph of a damaged artifact to begin the restoration pipeline.",
        icon="🖼️",
    )
    st.stop()


# ── Load image ──────────────────────────────────────────────────────────────
original_image = Image.open(uploaded_file).convert("RGB")


# ═══════════════════════════════════════════════════════════════════════════
#  PIPELINE EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

# Use session_state to cache results across re-runs (avoids re-running APIs
# every time the user interacts with a widget).
cache_key = uploaded_file.name + str(uploaded_file.size)

if "cache_key" not in st.session_state or st.session_state.cache_key != cache_key:
    # Clear stale cache when a new file is uploaded
    for k in ["vision_data", "payload", "restored_image", "model_data"]:
        st.session_state.pop(k, None)
    st.session_state.cache_key = cache_key

run_pipeline = auto_run or st.button("▶ Run Restoration Pipeline", use_container_width=True)

if run_pipeline:

    # ── Step 2: Vision Analysis ─────────────────────────────────────────────
    if "vision_data" not in st.session_state:
        with st.spinner("🔍 Analyzing artifact with Vision AI…"):
            vision_data = analyze_image(original_image)
            st.session_state.vision_data = vision_data
    else:
        vision_data = st.session_state.vision_data

    # ── Build payload ───────────────────────────────────────────────────────
    if "payload" not in st.session_state:
        payload = build_full_payload(vision_data)
        st.session_state.payload = payload
    else:
        payload = st.session_state.payload

    # ── Step 3: Inpainting ──────────────────────────────────────────────────
    if "restored_image" not in st.session_state:
        with st.spinner("🎨 Restoring artifact with Nano Banana inpainting…"):
            restored_image = restore_image(original_image, payload)
            st.session_state.restored_image = restored_image
    else:
        restored_image = st.session_state.restored_image

    # ── Step 4: 3D Generation ───────────────────────────────────────────────
    if "model_data" not in st.session_state:
        artifact_label = vision_data.get("artifact", {}).get("type", "Artifact")
        with st.spinner("🧊 Generating 3D model with Meshy…"):
            model_data = generate_3d_model(payload["prompt"], artifact_label)
            st.session_state.model_data = model_data
    else:
        model_data = st.session_state.model_data

    # ── All steps complete ──────────────────────────────────────────────────
    st.success("✅ Restoration pipeline complete!", icon="🎉")

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    #  RESULTS — SECTION 1: IMAGE COMPARISON
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown('<div class="step-badge">🖼️ Step 2 — Image Restoration Results</div>', unsafe_allow_html=True)

    col_orig, col_arrow, col_rest = st.columns([10, 1, 10])

    with col_orig:
        st.image(original_image, use_container_width=True)
        st.markdown('<p class="img-label">Original (Damaged)</p>', unsafe_allow_html=True)

    with col_arrow:
        st.markdown(
            "<div style='display:flex;align-items:center;justify-content:center;"
            "height:100%;font-size:2rem;color:#60a5fa;padding-top:120px'>→</div>",
            unsafe_allow_html=True,
        )

    with col_rest:
        st.image(st.session_state.restored_image, use_container_width=True)
        st.markdown('<p class="img-label">Restored (AI Enhanced)</p>', unsafe_allow_html=True)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    #  RESULTS — SECTION 2: VISION ANALYSIS + PROMPT
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown('<div class="step-badge">🔍 Step 3 — AI Vision Analysis & Restoration Prompt</div>', unsafe_allow_html=True)

    col_json, col_prompt = st.columns(2)

    with col_json:
        st.markdown("##### 📊 Vision API Response")

        artifact      = vision_data.get("artifact", {})
        condition     = vision_data.get("condition_assessment", {})
        confidence    = vision_data.get("confidence_score", 0)

        # Metric chips
        st.markdown(
            f"""
            <div class="metric-row">
              <div class="metric-chip">Type: <span>{artifact.get("type","—")}</span></div>
              <div class="metric-chip">Period: <span>{artifact.get("estimated_period","—")}</span></div>
              <div class="metric-chip">Material: <span>{artifact.get("material","—")}</span></div>
              <div class="metric-chip">Condition: <span>{condition.get("overall_condition","—")}</span></div>
              <div class="metric-chip">Severity: <span>{condition.get("damage_severity","—")}</span></div>
              <div class="metric-chip">Affected Area: <span>{condition.get("affected_area_percent","—")}%</span></div>
              <div class="metric-chip">AI Confidence: <span>{int(confidence*100)}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_raw_json:
            st.markdown("<br>", unsafe_allow_html=True)
            st.json(vision_data)

    with col_prompt:
        st.markdown("##### ✍️ Generated Restoration Prompt")

        st.code(payload["prompt"], language=None)

        if show_payload:
            st.markdown("**Full Inpainting Payload**")
            st.json(payload)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    #  RESULTS — SECTION 3: 3D MODEL VIEWER
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown('<div class="step-badge">🧊 Step 4 — Interactive 3D Model (Meshy)</div>', unsafe_allow_html=True)

    col_viewer, col_meta = st.columns([3, 1])

    with col_viewer:
        glb_url = model_data.get("glb_url", "")
        if glb_url:
            render_glb_viewer(glb_url, height=450)
        else:
            st.warning("No .glb URL returned from 3D service.")

    with col_meta:
        st.markdown("##### 📐 3D Model Metadata")
        st.markdown(
            f"""
            <div class="section-card" style="margin-top:0">
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                Task ID<br><span style="font-size:0.72rem">{model_data.get("task_id","—")}</span>
              </div>
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                Status<br><span class="status-success">{model_data.get("status","—")}</span>
              </div>
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                Polygons<br><span>{model_data.get("polygon_count",0):,}</span>
              </div>
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                Texture<br><span>{model_data.get("texture_resolution","—")}</span>
              </div>
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                PBR<br><span>{"Enabled" if model_data.get("pbr_enabled") else "Disabled"}</span>
              </div>
              <div class="metric-chip" style="display:block;margin-bottom:10px">
                Gen Time<br><span>{model_data.get("generation_time_seconds","—")}s</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### ⬇️ Download")
        st.markdown(
            f'<a href="{glb_url}" target="_blank" style="'
            "display:inline-block;background:linear-gradient(135deg,#1e40af,#1d4ed8);"
            "color:white;padding:8px 18px;border-radius:8px;text-decoration:none;"
            "font-size:0.85rem;font-weight:600;border:1px solid rgba(255,255,255,0.1);"
            '">Download .glb</a>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown(
        "<center><small style='color:#334155'>"
        "🏺 AI Artifact Restoration System · All API calls are mocked · "
        "Replace service functions with real API keys to activate production mode."
        "</small></center>",
        unsafe_allow_html=True,
    )
