"""Combines the two "experts" into one decision. THE TRAINED MODEL COMES FIRST (see analyze below).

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


def analyze(model, ask_gemini, threshold, trust_without_check=HIGH_CONFIDENCE, use_gemini_fallback=True):
    """MODEL FIRST. The trained model decides; Gemini (AI vision) is only asked when it is needed.

    model        : result of RiceClassifier.predict, or None if the model is not available
    ask_gemini   : a function that returns Gemini's diagnosis. It is called at most ONCE, and only when needed.
    threshold    : the model answers by itself from this confidence on
    trust_without_check : from this confidence the answer is accepted without asking Gemini anything

      model sure (>= trust_without_check) -> accepted at once, Gemini is not called (fast, saves free quota)
      model fairly sure (>= threshold)    -> accepted; Gemini only checks "is this a usable rice photo?"
                                             and can NEVER change the model's diagnosis
      model not sure                      -> Gemini is asked; if it is confident its answer is used (clearly labelled),
                                             otherwise the app says "unsure" and shows the model's possible matches
    """
    out = {
        "is_rice_plant": True, "photo_quality": "good", "plant_part": "unknown", "disease": "unsure",
        "confidence": "low", "visible_symptoms": "", "reasoning": "", "model_used": False,
        "gemini_called": False, "decision": "gemini_only", "candidates": [], "note": "",
    }

    # No trained model available: behave like the Gemini-only version.
    if model is None:
        g = ask_gemini()
        out.update(g)
        out["gemini_called"] = True
        out["gemini_label"] = g["disease"]
        return out

    label, conf = model["top"], model["confidence"]
    ranking = [(name, float(p)) for name, p in model["ranking"]]
    out.update(model_used=True, model_label=label, model_confidence=conf, model_ranking=ranking[:3])
    out["reasoning"] = f"Trained model: {label} ({conf:.0%})."
    accepted_confidence = "high" if conf >= max(threshold, HIGH_CONFIDENCE) else "medium"

    def add_gemini(g):
        out.update(is_rice_plant=g["is_rice_plant"], photo_quality=g["photo_quality"],
                   plant_part=g.get("plant_part", "unknown"), visible_symptoms=g["visible_symptoms"])
        out["gemini_called"] = True
        out["gemini_label"] = g["disease"]
        out["agreement"] = "agrees" if g["disease"] == label else "disagrees"
        out["reasoning"] = f"{out['reasoning']} AI vision: {g['disease']} ({g['confidence']}). {g['reasoning']}".strip()

    # 1) The model is sure: accept it, no Gemini call at all.
    if conf >= threshold and conf >= trust_without_check:
        out.update(disease=label, confidence=accepted_confidence, decision="model",
                   note=f"Identified by the AgriLens trained model ({conf:.0%} sure).")
        return out

    g = ask_gemini()
    add_gemini(g)

    # Gemini may stop a photo that is not rice or not usable. That is a photo check, not a diagnosis.
    if not g["is_rice_plant"] or g["photo_quality"] == "poor":
        out["decision"] = "stopped"
        return out

    # 2) The model is fairly sure: its diagnosis stands, whatever Gemini thinks.
    if conf >= threshold:
        out.update(disease=label, confidence=accepted_confidence, decision="model_checked",
                   note=f"Identified by the AgriLens trained model ({conf:.0%} sure). AI vision confirmed this is a usable rice photo.")
        return out

    # 3) The model is not sure: Gemini is the second choice, clearly labelled.
    if use_gemini_fallback and g["disease"] != "unsure" and g["confidence"] in ("medium", "high"):
        out.update(disease=g["disease"], confidence=g["confidence"], decision="gemini_fallback",
                   note="The trained model was not sure, so AI vision identified this instead. "
                        "AI vision is less tested than the trained model, so please be extra careful.")
        return out

    out["decision"] = "unsure"
    out["candidates"] = [(name, p) for name, p in ranking[:2] if p >= MIN_CANDIDATE]
    return out