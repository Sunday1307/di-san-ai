# 🏺 AI-Powered Historical Artifact Restoration System

A professional Streamlit web application that simulates a full AI pipeline for
restoring damaged historical artifacts and generating interactive 3D models.

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)

---

## 🧠 Pipeline Overview

```
Upload Image
    ↓
🔍  Vision AI       — Analyses artifact type, material, and damage
    ↓
✍️  Prompt Builder  — Crafts a targeted inpainting restoration prompt
    ↓
🎨  Nano Banana     — AI inpainting restores the damaged image
    ↓
🧊  Meshy 3D        — Generates an interactive .glb 3D model
    ↓
Display all results in the UI
```

---

## 📁 Project Structure

```
artifact_restore/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .streamlit/
│   └── secrets.toml          # Streamlit Cloud secrets template
├── services/
│   ├── __init__.py
│   ├── vision.py             # AI Vision API integration (mocked)
│   ├── inpainting.py         # Nano Banana inpainting API (mocked)
│   └── model3d.py            # Meshy 3D generation API (mocked)
└── utils/
    ├── __init__.py
    └── prompt_builder.py     # Constructs restoration prompts from vision data
```

---

## 🛠️ Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/your-username/artifact-restore.git
cd artifact-restore

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and fill in your real API keys

# 5. Run
streamlit run app.py
```

---

## ☁️ Deploying to Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Point it to `app.py`.
4. Under **Settings → Secrets**, add:

```toml
VISION_API_KEY = "your_key"
INPAINTING_API_KEY = "your_key"
MESHY_API_KEY = "your_key"
```

---

## 🔌 Switching from Mock to Real APIs

Each service file contains a clearly marked `MOCK IMPLEMENTATION` section with
the exact production code to substitute:

| Service | Real API | Endpoint |
|---|---|---|
| `services/vision.py` | OpenAI GPT-4V | `openai.chat.completions.create` |
| `services/inpainting.py` | Nano Banana | `POST /v1/inpaint` |
| `services/model3d.py` | Meshy | `POST /v2/image-to-3d` |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `Pillow` | Image processing |
| `numpy` | Array operations |
| `requests` | HTTP client for real API calls |
| `python-dotenv` | Local `.env` loading |

---

## 📜 License

MIT — free to use and modify.
