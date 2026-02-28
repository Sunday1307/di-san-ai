"""
services/model3d.py
-------------------
Simulates the Meshy 3D generation API.

Meshy (https://www.meshy.ai) generates 3-D models from images or text prompts.
In production, replace `generate_3d_model()` with a real API call to:
  POST https://api.meshy.ai/v2/image-to-3d
  Headers: { "Authorization": "Bearer <MESHY_API_KEY>" }
  Body:     { "image_url": "<hosted_url>", "enable_pbr": true, ... }

The mock returns one of several publicly available sample .glb files
so the embedded model viewer always has something to render.
"""

import os
import time
import random


# ── Sample .glb URLs (Creative Commons / royalty-free) ──────────────────────
# These are real, publicly accessible .glb files used purely for demo purposes.
SAMPLE_GLB_URLS = [
    # Khronos Group official sample models
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/main/2.0/Avocado/glTF-Binary/Avocado.glb",
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/main/2.0/AntiqueCamera/glTF-Binary/AntiqueCamera.glb",
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/main/2.0/BrainStem/glTF-Binary/BrainStem.glb",
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/main/2.0/CesiumMilkTruck/glTF-Binary/CesiumMilkTruck.glb",
]

# Default fallback (always works)
FALLBACK_GLB_URL = SAMPLE_GLB_URLS[1]  # AntiqueCamera — thematically appropriate


# ── helpers ────────────────────────────────────────────────────────────────

def _get_api_key() -> str:
    try:
        import streamlit as st
        return st.secrets.get("MESHY_API_KEY", os.getenv("MESHY_API_KEY", "demo-key"))
    except Exception:
        return os.getenv("MESHY_API_KEY", "demo-key")


# ── public API ──────────────────────────────────────────────────────────────

def generate_3d_model(restoration_prompt: str, artifact_type: str = "") -> dict:
    """
    Request a 3-D model from the Meshy API based on the restored artifact.

    Parameters
    ----------
    restoration_prompt : str
        The text prompt describing the artifact (used as Meshy text-to-3D input).
    artifact_type : str
        Short label for the artifact type (used in mock metadata).

    Returns
    -------
    dict
        Response containing the .glb URL, task ID, and generation metadata.

    Notes
    -----
    MOCK IMPLEMENTATION.  In production, replace the body with:

        import requests

        # Step 1 — Create task
        task_resp = requests.post(
            "https://api.meshy.ai/v2/image-to-3d",
            headers={"Authorization": f"Bearer {_get_api_key()}"},
            json={
                "image_url": hosted_image_url,
                "enable_pbr": True,
                "ai_model": "meshy-4",
            },
            timeout=30,
        )
        task_resp.raise_for_status()
        task_id = task_resp.json()["result"]

        # Step 2 — Poll until complete
        while True:
            poll = requests.get(
                f"https://api.meshy.ai/v2/image-to-3d/{task_id}",
                headers={"Authorization": f"Bearer {_get_api_key()}"},
            )
            data = poll.json()
            if data["status"] == "SUCCEEDED":
                return {"glb_url": data["model_urls"]["glb"], "task_id": task_id}
            time.sleep(5)
    """
    _api_key = _get_api_key()  # noqa: F841 — would be used in real request

    # Simulate Meshy processing time (typically 30-120s; shortened for demo)
    time.sleep(random.uniform(2.5, 4.0))

    glb_url = random.choice(SAMPLE_GLB_URLS)

    return {
        "task_id": f"meshy-mock-{random.randint(100000, 999999)}",
        "status": "SUCCEEDED",
        "glb_url": glb_url,
        "artifact_label": artifact_type or "Historical Artifact",
        "polygon_count": random.randint(18_000, 95_000),
        "texture_resolution": "2048x2048",
        "pbr_enabled": True,
        "generation_time_seconds": round(random.uniform(28, 95), 1),
    }
