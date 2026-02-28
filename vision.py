"""
services/vision.py
------------------
Simulates an AI Vision API (e.g., GPT-4V or Google Vision) that analyzes
an uploaded artifact image and returns structured metadata in JSON format.

In production: replace the `analyze_image()` body with a real API call.
"""

import os
import time
import random
from PIL import Image


# ── helpers ────────────────────────────────────────────────────────────────

def _get_api_key() -> str:
    """
    Retrieve the Vision API key from Streamlit secrets or environment variables.
    Falls back gracefully so the mock still works locally without any key set.
    """
    try:
        import streamlit as st
        return st.secrets.get("VISION_API_KEY", os.getenv("VISION_API_KEY", "demo-key"))
    except Exception:
        return os.getenv("VISION_API_KEY", "demo-key")


def _estimate_artifact_type(image: Image.Image) -> dict:
    """
    Simple heuristic to vary mock responses based on image dimensions/tone.
    Makes the simulation feel more dynamic for demos.
    """
    w, h = image.size
    aspect = w / h

    artifact_pool = [
        {
            "artifact_type": "Ancient Greek Amphora",
            "period": "5th century BCE",
            "material": "Terracotta",
            "origin": "Athens, Greece",
        },
        {
            "artifact_type": "Medieval Illuminated Manuscript",
            "period": "12th century CE",
            "material": "Vellum with gold leaf",
            "origin": "Northern France",
        },
        {
            "artifact_type": "Egyptian Limestone Relief",
            "period": "New Kingdom, 1350 BCE",
            "material": "Painted limestone",
            "origin": "Thebes, Egypt",
        },
        {
            "artifact_type": "Roman Marble Bust",
            "period": "2nd century CE",
            "material": "Carrara marble",
            "origin": "Rome, Italy",
        },
        {
            "artifact_type": "Tang Dynasty Ceramic Figure",
            "period": "618–907 CE",
            "material": "Glazed ceramic (sancai)",
            "origin": "Chang'an, China",
        },
    ]

    # Deterministically pick based on aspect ratio bucket so the same image
    # always yields the same mock result within a session.
    idx = int(aspect * 10) % len(artifact_pool)
    return artifact_pool[idx]


# ── public API ──────────────────────────────────────────────────────────────

def analyze_image(image: Image.Image) -> dict:
    """
    Send an image to the Vision API and receive structured analysis JSON.

    Parameters
    ----------
    image : PIL.Image.Image
        The uploaded artifact image.

    Returns
    -------
    dict
        Structured JSON response with artifact metadata, damage assessment,
        and suggested restoration actions.

    Notes
    -----
    MOCK IMPLEMENTATION — In production, replace this function body with:
        • An OpenAI GPT-4V call  (openai.chat.completions.create)
        • A Google Cloud Vision call
        • Any comparable multimodal model endpoint
    """
    _api_key = _get_api_key()  # noqa: F841 — would be used in real request

    # Simulate network latency
    time.sleep(random.uniform(1.2, 2.0))

    base = _estimate_artifact_type(image)
    w, h = image.size

    return {
        "vision_api_version": "v2.1-mock",
        "artifact": {
            "type": base["artifact_type"],
            "estimated_period": base["period"],
            "material": base["material"],
            "origin": base["origin"],
            "dimensions_px": {"width": w, "height": h},
        },
        "condition_assessment": {
            "overall_condition": random.choice(["Poor", "Fair", "Good"]),
            "damage_types": random.sample(
                [
                    "surface_cracks",
                    "color_fading",
                    "missing_fragments",
                    "staining",
                    "corrosion",
                    "abrasion",
                ],
                k=random.randint(2, 4),
            ),
            "damage_severity": random.choice(["Moderate", "Severe", "Minor"]),
            "affected_area_percent": random.randint(15, 65),
        },
        "restoration_recommendations": {
            "priority": "High",
            "techniques": random.sample(
                [
                    "digital_inpainting",
                    "color_correction",
                    "texture_reconstruction",
                    "crack_filling",
                    "fragment_reintegration",
                ],
                k=3,
            ),
            "estimated_complexity": random.choice(["Medium", "High", "Very High"]),
        },
        "confidence_score": round(random.uniform(0.82, 0.97), 3),
    }
