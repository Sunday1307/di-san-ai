"""
utils/prompt_builder.py
-----------------------
Transforms raw Vision API JSON into a structured inpainting prompt
that can be sent to an image restoration model (e.g., Nano Banana).

Keeping prompt construction separate from service logic makes it easy
to swap or fine-tune prompts without touching API integration code.
"""


def build_restoration_prompt(vision_data: dict) -> str:
    """
    Construct a detailed inpainting/restoration prompt from vision analysis.

    Parameters
    ----------
    vision_data : dict
        The structured JSON returned by `services/vision.analyze_image()`.

    Returns
    -------
    str
        A rich natural-language prompt optimised for inpainting models.
    """
    artifact = vision_data.get("artifact", {})
    condition = vision_data.get("condition_assessment", {})
    recs = vision_data.get("restoration_recommendations", {})

    artifact_type   = artifact.get("type", "historical artifact")
    period          = artifact.get("estimated_period", "unknown period")
    material        = artifact.get("material", "unknown material")
    origin          = artifact.get("origin", "unknown origin")
    damage_types    = condition.get("damage_types", [])
    severity        = condition.get("damage_severity", "moderate")
    techniques      = recs.get("techniques", [])

    # ── Damage description clause ──────────────────────────────────────────
    damage_desc = (
        ", ".join(damage_types).replace("_", " ")
        if damage_types
        else "general deterioration"
    )

    # ── Technique clause ───────────────────────────────────────────────────
    technique_desc = (
        ", ".join(techniques).replace("_", " ")
        if techniques
        else "careful digital restoration"
    )

    prompt = (
        f"Professionally restore this {artifact_type} from {period}, "
        f"originating from {origin}, made of {material}. "
        f"The artifact shows {severity.lower()} damage including {damage_desc}. "
        f"Apply {technique_desc} to return the piece to its original appearance. "
        f"Preserve authentic historical textures, accurate pigmentation, and period-correct "
        f"surface patina. Remove all signs of deterioration while maintaining scholarly "
        f"accuracy. Output should be photorealistic, museum-quality restoration."
    )

    return prompt


def build_full_payload(vision_data: dict) -> dict:
    """
    Build the complete payload dictionary sent to the inpainting API.

    Returns
    -------
    dict
        Payload with prompt, negative prompt, and generation parameters.
    """
    return {
        "prompt": build_restoration_prompt(vision_data),
        "negative_prompt": (
            "cartoonish, over-saturated, anachronistic elements, modern artefacts, "
            "blurry, low quality, watermarks, noise, distortion"
        ),
        "guidance_scale": 7.5,
        "num_inference_steps": 50,
        "strength": 0.75,
        "seed": 42,
    }
