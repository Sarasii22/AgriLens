"""AgriLens engine.

Does the real work for the app and for the evaluation script:
  1. prepare_image()   shrinks the photo so it is quick and cheap to send
  2. diagnose()        asks Gemini to choose ONE label from a fixed list
  3. load_cards()      reads the disease cards (our verified knowledge base)
  4. advice_from_card()  writes advice using ONLY the matching card
  5. general_advice()  careful fallback when the app is not sure
"""
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
CARDS_DIR = BASE_DIR / "cards"

# Check which models your free key can use (run check_setup.py) and change if needed.
DEFAULT_MODEL = "gemini-3.8-flash"

LANGUAGES = ["English", "Sinhala", "Tamil"]

# The fixed list of answers the AI is allowed to give. Each one has a card in cards/.
DISEASE_NAMES = {
    "leaf_blast": "Rice leaf blast",
    "neck_blast": "Rice neck blast",
    "brown_spot": "Rice brown spot",
    "narrow_brown_spot": "Rice narrow brown spot",
    "hispa": "Rice hispa (insect damage)",
    "healthy": "Healthy rice plant",
}
VALID_LABELS = set(DISEASE_NAMES) | {"unsure"}

SAFETY_NOTE = (
    "AgriLens gives general guidance, not a certain diagnosis. "
    "If the problem is spreading or serious, show the plant to your nearest "
    "Department of Agriculture or agrarian services officer before spending money on chemicals."
)


# ---------------------------------------------------------------- settings
def read_setting(name, default=None):
    """Read a setting from an environment variable, or from .streamlit/secrets.toml."""
    value = os.getenv(name)
    if value:
        return value.strip()
    secrets_file = BASE_DIR / ".streamlit" / "secrets.toml"
    if secrets_file.exists():
        text = secrets_file.read_text(encoding="utf-8")
        match = re.search(
            rf'^\s*{name}\s*=\s*["\']([^"\']+)["\']', text, flags=re.MULTILINE
        )
        if match:
            return match.group(1).strip()
    return default


def make_client(api_key):
    # 60 second limit so a stuck request shows an error instead of waiting forever
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))


# ------------------------------------------------------------------ images
def prepare_image(file_bytes, max_side=1024):
    """Fix phone rotation, convert to JPEG, and shrink. Returns (bytes, mime_type)."""
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue(), "image/jpeg"


# ------------------------------------------------------------ API helpers
def _with_retry(fn, tries=4):
    """Free tiers sometimes say 'busy' (429/503). Wait a little and try again."""
    delay = 4
    for attempt in range(tries):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001
            message = str(error)
            transient = any(
                code in message
                for code in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded")
            )
            if not transient or attempt == tries - 1:
                raise
            time.sleep(delay)
            delay *= 2


def _generate_text(client, model, system_prompt, contents, temperature=0.3):
    def call():
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )

    response = _with_retry(call)
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("The AI returned an empty answer. Please try again.")
    return text


# --------------------------------------------------------------- diagnosis
PART_VALUES = {"leaf", "leaf_sheath_or_stem", "grain_head", "whole_plant_or_field", "other"}

# A label is only believable if the right plant part is in the photo.
# Neck blast, for example, can only be seen on a grain head, never on leaves alone.
ALLOWED_PARTS = {
    "leaf_blast": {"leaf", "whole_plant_or_field"},
    "neck_blast": {"grain_head"},
    "narrow_brown_spot": {"leaf", "leaf_sheath_or_stem", "whole_plant_or_field"},
    "hispa": {"leaf", "whole_plant_or_field"},
}


class Diagnosis(BaseModel):
    # The order matters: the AI fills these in order, so it looks first, then decides.
    is_rice_plant: bool = Field(
        description="True only if the photo clearly shows a rice plant (leaf, stem or grain head)."
    )
    photo_quality: str = Field(description="Either 'good' or 'poor'.")
    plant_part: str = Field(
        description="Main part shown: leaf, leaf_sheath_or_stem, grain_head, whole_plant_or_field, or other."
    )
    visible_symptoms: str = Field(description="One or two plain sentences describing what is visible.")
    disease: str = Field(
        description="One of: leaf_blast, neck_blast, brown_spot, narrow_brown_spot, hispa, healthy, unsure."
    )
    confidence: str = Field(description="One of: low, medium, high.")
    reasoning: str = Field(description="One sentence explaining the choice.")


DIAGNOSE_PROMPT = """You are a rice plant problem identification assistant for a farmer-support app in Sri Lanka.
You receive ONE photo. Work in this order: (1) which plant part is shown, (2) what you can actually see, (3) the label.

plant_part must be one of:
- leaf: leaf blades are the main thing in the photo
- leaf_sheath_or_stem: the stem or the leaf sheath is the main thing
- grain_head: the grain head (panicle) is visible, with the neck just below it
- whole_plant_or_field: a wide view of a whole plant or a field
- other: anything else

Labels for "disease":
- leaf_blast: spots on the LEAF BLADES that are spindle-shaped (wide in the middle, pointed ends) with brown or reddish-brown edges and grey or ash-coloured centres.
- neck_blast: ONLY when a grain head (panicle) is visible AND the neck just below it is brown or black; the grain head may bend, break or look bleached with empty grains. NEVER choose neck_blast for a photo that shows only leaves, even if the leaves are brown or dry.
- brown_spot: small dark brown spots up to large oval or round spots with a dark brown edge and a lighter reddish-brown or grey centre; may also darken the grains.
- narrow_brown_spot: short, narrow, straight brown lines running parallel to the leaf veins.
- hispa: insect damage; white or silvery parallel streaks or scraped patches on the leaf surface, sometimes pale blisters, sometimes small spiny dark beetles.
- healthy: evenly green plant with no spots, streaks or discolouration.
- unsure: use this when none of the above clearly fits, the symptoms are unclear, several labels are equally likely, or the problem is something else (for example a nutrient problem).

Rules:
- Set is_rice_plant to false if the photo does not clearly show a rice plant.
- Set photo_quality to "poor" if the photo is too blurry, too dark, too far away, or the affected part is not visible. Otherwise "good".
- A leaf that is only brown, dry or dead, with no clear spots or lines, is NOT enough for any disease: choose "unsure".
- Never guess. If you are not sure, choose "unsure" with confidence "low".
- Use confidence "high" only when the typical symptoms are clearly visible.
- visible_symptoms: describe only what you can actually see.
- Return only the JSON object."""


def _extract_json(response):
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, BaseModel):
            return parsed.model_dump()
        if isinstance(parsed, dict):
            return parsed
    text = (response.text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)


def _clean_diagnosis(data):
    """Never trust the AI blindly: force every field into a safe, known value."""
    disease = str(data.get("disease", "unsure")).strip().lower().replace(" ", "_")
    if disease not in VALID_LABELS:
        disease = "unsure"

    confidence = str(data.get("confidence", "low")).strip().lower()
    if confidence not in {"low", "medium", "high"}:
        confidence = "low"

    quality = "good" if str(data.get("photo_quality", "poor")).strip().lower() == "good" else "poor"

    is_rice = data.get("is_rice_plant", False)
    if isinstance(is_rice, str):
        is_rice = is_rice.strip().lower() == "true"

    part = str(data.get("plant_part", "")).strip().lower().replace(" ", "_")
    if part not in PART_VALUES:
        part = "unknown"

    reasoning = str(data.get("reasoning", "")).strip()

    # Consistency check: a label that does not fit the plant part shown is not trusted.
    allowed = ALLOWED_PARTS.get(disease)
    if allowed is not None and part != "unknown" and part not in allowed:
        reasoning = (
            f"{reasoning} [Adjusted by AgriLens: '{disease}' does not match the plant part "
            f"shown ('{part}'), so the answer was changed to 'unsure'.]"
        ).strip()
        disease = "unsure"
        confidence = "low"

    return {
        "is_rice_plant": bool(is_rice),
        "photo_quality": quality,
        "plant_part": part,
        "disease": disease,
        "confidence": confidence,
        "visible_symptoms": str(data.get("visible_symptoms", "")).strip(),
        "reasoning": reasoning,
    }


def diagnose(client, model, image_bytes, mime_type="image/jpeg"):
    """Step 1 of the pipeline: look at the photo and pick a label from the fixed list."""
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    def call():
        return client.models.generate_content(
            model=model,
            contents=[image_part, "Classify this photo."],
            config=types.GenerateContentConfig(
                system_instruction=DIAGNOSE_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=Diagnosis,
            ),
        )

    response = _with_retry(call)
    return _clean_diagnosis(_extract_json(response))


def predicted_label(diagnosis):
    """One simple label per photo, used by the evaluation script."""
    if not diagnosis["is_rice_plant"]:
        return "not_rice"
    return diagnosis["disease"]


# ------------------------------------------------------------------- cards
@dataclass
class Card:
    id: str
    name: str
    verified: bool
    source_name: str
    source_url: str
    accessed: str
    body: str


def parse_card(text):
    """Cards are Markdown files with a small 'key: value' header between --- lines."""
    meta = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        header, body = parts[1], parts[2]
        for line in header.strip().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_cards():
    """Read every card in cards/ and index it by its id."""
    cards = {}
    for path in sorted(CARDS_DIR.glob("*.md")):
        meta, body = parse_card(path.read_text(encoding="utf-8"))
        card_id = meta.get("id")
        if not card_id:
            continue
        cards[card_id] = Card(
            id=card_id,
            name=meta.get("name", card_id),
            verified=meta.get("verified", "no").lower() == "yes",
            source_name=meta.get("source_name", ""),
            source_url=meta.get("source_url", ""),
            accessed=meta.get("accessed", ""),
            body=body,
        )
    return cards


# ------------------------------------------------------------------ advice
CARD_ADVICE_PROMPT = """You are AgriLens, helping a small-scale rice farmer in Sri Lanka.
Write advice about "{disease_name}" using ONLY the reference card below.

Rules:
- Use only facts that are in the card. If something is not in the card, do not add it.
- Never name specific pesticides, brands or doses. If chemical control matters, tell the farmer to ask the nearest Department of Agriculture or agrarian services officer.
- Use simple, short sentences and no technical jargon.
- Reply entirely in {language}, including the headings.
- Use these headings (adapt them if the plant is healthy): What it is / How to recognise it / What you can do now / When to get help.
- Keep it under 200 words.

REFERENCE CARD:
{card_body}
"""

GENERAL_ADVICE_PROMPT = """You are AgriLens, helping a small-scale rice farmer in Sri Lanka.
The photo may show a rice plant problem, but the app could not identify it with confidence.
Give cautious, general guidance only.

Rules:
- Start with one or two simple sentences on what you can see, and say clearly that you are not sure what the problem is.
- Ask for a clearer, closer, well-lit photo of one affected leaf or grain head.
- Give only safe, general good-practice steps (check the field, remove a few badly affected leaves, avoid too much nitrogen fertiliser, keep weeds down, check water management).
- Do not state any disease as certain. Do not name pesticides, brands or doses.
- Tell the farmer to show the plant to the nearest Department of Agriculture or agrarian services officer.
- Use simple, short sentences. Reply entirely in {language}. Keep it under 150 words.
"""


# --------------------------------------------- friendly, easy-to-scan advice
# The AI returns short POINTS (not paragraphs). The layout is built here in Python, so it always looks the same.
class AdviceCard(BaseModel):
    summary: str = Field(description="ONE short sentence (under 20 words) saying what this is.")
    signs: list[str] = Field(description="2 to 4 short points (under 12 words each).")
    actions: list[str] = Field(description="3 to 4 short steps the farmer can do now, most important first.")
    avoid: list[str] = Field(description="0 to 2 short things NOT to do.")
    get_help: list[str] = Field(description="1 to 2 short points on when and whom to ask for help.")


ADVICE_HEADINGS = {
    "English": {
        "signs": "🔎 Signs to look for", "seen": "👀 What the photo shows", "actions": "✅ What you can do now",
        "avoid": "⚠️ Please avoid", "help": "📞 When to ask for help",
    },
    "Sinhala": {
        "signs": "🔎 හඳුනාගන්නා ලක්ෂණ", "seen": "👀 ඡායාරූපයේ පෙනෙන දේ", "actions": "✅ දැන් කළ හැකි දේ",
        "avoid": "⚠️ වළක්වා ගන්න", "help": "📞 උපදෙස් ගත යුත්තේ කවදාද",
    },
    "Tamil": {
        "signs": "🔎 கவனிக்க வேண்டிய அறிகுறிகள்", "seen": "👀 புகைப்படத்தில் தெரிவது", "actions": "✅ இப்போது செய்யக்கூடியவை",
        "avoid": "⚠️ தவிர்க்கவும்", "help": "📞 எப்போது உதவி கேட்க வேண்டும்",
    },
}

CARD_POINTS_PROMPT = """You are AgriLens, helping a small-scale rice farmer in Sri Lanka.
Explain "{disease_name}" using ONLY the reference card below.

Write SHORT, EASY-TO-SCAN POINTS. Do NOT write paragraphs.
- summary: ONE short sentence (under 20 words) saying what this is.
- signs: 2 to 4 points on how to recognise it in the field. (If the plant is healthy: how a healthy plant looks.)
- actions: 3 to 4 simple steps the farmer can do now, most important first. Start each step with a verb.
- avoid: 0 to 2 things NOT to do. Leave it empty if the card gives nothing to avoid.
- get_help: 1 to 2 points on when and whom to ask for help.
- Every point must be under 12 words, in plain everyday words. No jargon and no long sentences.
- Use only facts that are in the card. Never add facts.
- Never name pesticides, brands or doses. If chemical control matters, say to ask the nearest Department of Agriculture or agrarian services officer.
- Write EVERYTHING in {language}.

REFERENCE CARD:
{card_body}
"""

GENERAL_POINTS_PROMPT = """You are AgriLens, helping a small-scale rice farmer in Sri Lanka.
The photo may show a rice plant problem, but the app could not identify it with confidence.
Give cautious, general guidance as SHORT, EASY-TO-SCAN POINTS. Do NOT write paragraphs.
- summary: ONE short sentence saying that you are NOT sure what the problem is.
- signs: 1 to 3 points on what you can actually see in the photo.
- actions: 3 to 4 safe, general steps (for example: take a closer photo of one affected leaf in daylight; check nearby plants; keep weeds down).
- avoid: 1 to 2 points (for example: do not spray or buy chemicals before an officer has seen the plant).
- get_help: 1 to 2 points telling the farmer to show the plant to the nearest Department of Agriculture or agrarian services officer.
- Every point must be under 12 words, in plain everyday words.
- Do not state any disease as certain. Never name pesticides, brands or doses.
- Write EVERYTHING in {language}.
"""

_BULLET_START = re.compile(r"^\s*(?:[-\u2022*]|\d+[.)])\s+")


def _clean_points(items, limit):
    points = []
    for item in items or []:
        text = _BULLET_START.sub("", str(item)).strip()
        if text:
            points.append(text)
    return points[:limit]


def format_advice(data, language, general=False):
    """Turns the AI's points into a clean Markdown layout. Raises ValueError if there is nothing usable."""
    headings = ADVICE_HEADINGS.get(language, ADVICE_HEADINGS["English"])
    summary = " ".join(str(data.get("summary", "")).split())
    signs = _clean_points(data.get("signs"), 4)
    actions = _clean_points(data.get("actions"), 4)
    avoid = _clean_points(data.get("avoid"), 2)
    get_help = _clean_points(data.get("get_help"), 2)
    if not summary and not signs and not actions:
        raise ValueError("The AI returned no usable advice.")

    parts = []
    if summary:
        parts.append(f"**{summary}**")
    if signs:
        parts.append(f"**{headings['seen' if general else 'signs']}**\n\n" + "\n".join(f"- {point}" for point in signs))
    if actions:
        parts.append(f"**{headings['actions']}**\n\n" + "\n".join(f"{i}. {point}" for i, point in enumerate(actions, 1)))
    if avoid:
        parts.append(f"**{headings['avoid']}**\n\n" + "\n".join(f"- {point}" for point in avoid))
    if get_help:
        parts.append(f"**{headings['help']}**\n\n" + "\n".join(f"- {point}" for point in get_help))
    return "\n\n".join(parts)


def _generate_points(client, model, system_prompt, contents):
    def call():
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=AdviceCard,
            ),
        )

    return _extract_json(_with_retry(call))


def advice_from_card(client, model, disease_name, card_body, language):
    """Step 3 of the pipeline: advice grounded in the card, shown as short, scannable points."""
    try:
        system_prompt = CARD_POINTS_PROMPT.format(disease_name=disease_name, language=language, card_body=card_body)
        data = _generate_points(client, model, system_prompt, "Write the advice now.")
        return format_advice(data, language)
    except (ValueError, KeyError, TypeError):
        # The AI did not return usable points (API errors are NOT caught here). Fall back to plain text.
        system_prompt = CARD_ADVICE_PROMPT.format(disease_name=disease_name, language=language, card_body=card_body)
        return _generate_text(client, model, system_prompt, "Write the advice now.", temperature=0.2)


def general_advice(client, model, image_bytes, mime_type, language):
    """Fallback when the app is not sure. Always shown as unverified."""
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    try:
        data = _generate_points(client, model, GENERAL_POINTS_PROMPT.format(language=language), [image_part, "Please help."])
        return format_advice(data, language, general=True)
    except (ValueError, KeyError, TypeError):
        system_prompt = GENERAL_ADVICE_PROMPT.format(language=language)
        return _generate_text(client, model, system_prompt, [image_part, "Please help."], temperature=0.3)