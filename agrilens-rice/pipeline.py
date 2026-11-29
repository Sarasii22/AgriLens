"""Combines the two "experts" into one decision.

  Gemini (AI vision) is the GATEKEEPER: is this a rice plant? is the photo usable? which plant part is shown?
  The trained classifier is the DIAGNOSER: which of the 5 classes is it, and how sure is it?

The result keeps the same keys the app already uses (disease, confidence, ...), so the rest of the app
does not need to change. A "low" confidence sends the app to its cautious, unverified guidance.
"""

# A label is only believable if the right plant part is in the photo (neck blast only exists on a grain head).
ALLOWED_PARTS = {
    "leaf_blast": {"leaf", "whole_plant_or_field"},
    "neck_blast": {"grain_head"},
    "narrow_brown_spot": {"leaf", "leaf_sheath_or_stem", "whole_plant_or_field"},
    "hispa": {"leaf", "whole_plant_or_field"},
}

HIGH_CONFIDENCE = 0.90      # model probability from which the result is shown as "high" confidence
MIN_CANDIDATE = 0.20        # a second guess is only listed if the model gives it at least this much


def combine(gemini, model, threshold):
    """gemini: dict from engine.diagnose.  model: dict from RiceClassifier.predict, or None.  threshold: 0-1."""
    out = dict(gemini)
    out["gemini_label"] = gemini["disease"]
    out["model_used"] = False
    out["decision"] = "gemini_only"
    out["candidates"] = []

    # Gate 1: not rice, or an unusable photo. The classifier is not asked at all.
    if not gemini["is_rice_plant"] or gemini["photo_quality"] == "poor":
        out["decision"] = "stopped"
        return out

    # No trained model available: behave exactly like the Gemini-only version.
    if model is None:
        return out

    label, confidence = model["top"], model["confidence"]
    out["model_used"] = True
    out["model_label"] = label
    out["model_confidence"] = confidence
    out["model_ranking"] = [(name, float(p)) for name, p in model["ranking"][:3]]
    out["agreement"] = "agrees" if gemini["disease"] == label else "disagrees"

    summary = f"Trained model: {label} ({confidence:.0%}). AI vision opinion: {gemini['disease']} ({gemini['confidence']})."
    out["reasoning"] = f"{gemini['reasoning']} | {summary}".strip(" |")

    # Gate 2: does the model's answer fit the plant part Gemini sees?
    part = gemini.get("plant_part", "unknown")
    allowed = ALLOWED_PARTS.get(label)
    part_conflict = allowed is not None and part not in ("unknown", None) and part not in allowed

    if part_conflict:
        out["reasoning"] += f" [The model's answer '{label}' does not fit the plant part shown ('{part}'), so it was not trusted.]"

    if confidence >= threshold and not part_conflict:
        out["disease"] = label
        out["confidence"] = "high" if confidence >= max(threshold, HIGH_CONFIDENCE) else "medium"
        out["decision"] = "model"
    else:
        out["disease"] = "unsure"
        out["confidence"] = "low"
        out["decision"] = "unsure"
        out["candidates"] = [(name, float(p)) for name, p in model["ranking"][:2] if p >= MIN_CANDIDATE]
    return out