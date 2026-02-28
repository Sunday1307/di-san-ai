"""
services/inpainting.py
----------------------
Simulates the Nano Banana inpainting API.

Nano Banana is an AI-powered image inpainting / restoration service.
In production, replace `restore_image()` with a real HTTP request to:
  POST https://api.nanobana.ai/v1/inpaint
  Headers: { "Authorization": "Bearer <INPAINTING_API_KEY>" }
  Body:     multipart/form-data with image + JSON payload

This mock applies subtle image processing transforms so the UI
actually shows a visually different "restored" image.
"""

import os
import io
import time
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


# ── helpers ────────────────────────────────────────────────────────────────

def _get_api_key() -> str:
    try:
        import streamlit as st
        return st.secrets.get("INPAINTING_API_KEY", os.getenv("INPAINTING_API_KEY", "demo-key"))
    except Exception:
        return os.getenv("INPAINTING_API_KEY", "demo-key")


def _apply_mock_restoration(image: Image.Image) -> Image.Image:
    """
    Apply a series of image transforms to visually simulate restoration.

    Steps:
      1. Slight sharpening  — removes perceived blurriness / wear
      2. Contrast boost     — revives faded pigments
      3. Saturation lift    — restores vibrancy
      4. Brightness tweak   — counters darkening from age
      5. Warm tone overlay  — adds warm museum-lighting feel
      6. Final smooth pass  — evens out harsh artifacts
    """
    img = image.copy().convert("RGB")

    # 1. Sharpen
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=3))

    # 2. Contrast
    img = ImageEnhance.Contrast(img).enhance(1.25)

    # 3. Saturation
    img = ImageEnhance.Color(img).enhance(1.20)

    # 4. Brightness
    img = ImageEnhance.Brightness(img).enhance(1.10)

    # 5. Warm tone overlay — blend a low-opacity amber layer
    overlay = Image.new("RGB", img.size, (255, 240, 200))
    img = Image.blend(img, overlay, alpha=0.06)

    # 6. Gentle smoothing to unify the result
    img = img.filter(ImageFilter.SMOOTH_MORE)

    return img


# ── public API ──────────────────────────────────────────────────────────────

def restore_image(image: Image.Image, payload: dict) -> Image.Image:
    """
    Submit an image and restoration payload to the Nano Banana API.

    Parameters
    ----------
    image : PIL.Image.Image
        The original artifact image to restore.
    payload : dict
        Prompt and generation parameters from `utils/prompt_builder.build_full_payload()`.

    Returns
    -------
    PIL.Image.Image
        The restored image.

    Notes
    -----
    MOCK IMPLEMENTATION.  In production, replace the function body with:

        import requests, base64

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        response = requests.post(
            "https://api.nanobana.ai/v1/inpaint",
            headers={"Authorization": f"Bearer {_get_api_key()}"},
            files={"image": ("artifact.png", buf, "image/png")},
            data={"payload": json.dumps(payload)},
            timeout=120,
        )
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    """
    _api_key = _get_api_key()  # noqa: F841 — would be used in real request

    # Simulate processing latency (inpainting is GPU-intensive)
    time.sleep(random.uniform(2.0, 3.5))

    restored = _apply_mock_restoration(image)
    return restored
