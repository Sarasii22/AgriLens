"""Adds the trained model to your app.py without touching your design.

Run it once, from the project folder:

    python apply_model_patch.py

It makes a backup (app.py.bak) first. If any part of your app.py does not look as expected,
it changes NOTHING and tells you which part, so you can send that message to Claude.
You can pass another file name:  python apply_model_patch.py my_app.py
"""
import re
import shutil
import sys
from pathlib import Path

target = Path(sys.argv[1] if len(sys.argv) > 1 else "app.py")
if not target.exists():
    sys.exit(f"File not found: {target}. Run this from your project folder.")

text = target.read_text(encoding="utf-8")
if "from classifier import try_load_classifier" in text:
    sys.exit("This file is already patched. Nothing to do.")

problems = []


def replace_once(name, old, new):
    global text
    if old in text:
        text = text.replace(old, new, 1)
    else:
        problems.append(name)


def replace_block(name, pattern, new):
    """Replace a whole top-level function (it ends where the next line that starts at column 0 begins)."""
    global text
    match = re.search(pattern, text, flags=re.DOTALL)
    if match:
        rest = text[match.end():].lstrip("\n")
        text = text[: match.start()] + new + "\n\n\n" + rest      # always two blank lines after it
    else:
        problems.append(name)


# 1) imports
replace_once("import history line", "import history\n", "import history\nfrom classifier import try_load_classifier\n")
replace_once("end of the engine import", "    read_setting,\n)\n", "    read_setting,\n)\nfrom pipeline import combine\n")

# 2) load the trained model once
replace_once(
    "cards = load_cards() line",
    "cards = load_cards()\n",
    '''cards = load_cards()


@st.cache_resource
def get_classifier():
    return try_load_classifier()


classifier, classifier_note = get_classifier()
if classifier is None:
    st.sidebar.warning("Trained model not loaded, so AgriLens is using AI vision only. " + classifier_note)
''',
)

# 3) the analysis step: Gemini checks the photo, the trained model diagnoses it
replace_block(
    "cached_diagnosis function",
    r"@st\.cache_data\(show_spinner=False\)\ndef cached_diagnosis\(.*?(?=\n+[^\s])",
    '''@st.cache_data(show_spinner=False)
def cached_diagnosis(image_bytes, model_name, _client):
    gemini_result = diagnose(_client, model_name, image_bytes, "image/jpeg")
    model_result = None
    photo_ok = gemini_result["is_rice_plant"] and gemini_result["photo_quality"] != "poor"
    if classifier is not None and photo_ok:      # the trained model only sees photos that passed the checks
        try:
            model_result = classifier.predict(image_bytes)
        except Exception:  # noqa: BLE001
            model_result = None
    threshold = classifier.threshold if classifier is not None else 1.0
    return combine(gemini_result, model_result, threshold)''',
)

# 4) the "What the AI saw" box also shows the model's guesses
replace_block(
    "show_details function",
    r"def show_details\(diagnosis\):.*?(?=\n+[^\s])",
    '''def show_details(diagnosis):
    with st.expander("What the AI saw"):
        st.write(f"**Plant part:** {diagnosis.get('plant_part', 'n/a')}")
        st.write(f"**Seen:** {diagnosis['visible_symptoms'] or 'n/a'}")
        st.write(f"**Why:** {diagnosis['reasoning'] or 'n/a'}")
        st.write(f"**Confidence:** {diagnosis['confidence']}  |  **Photo quality:** {diagnosis['photo_quality']}")
        if diagnosis.get("model_used"):
            guesses = ", ".join(f"{DISEASE_NAMES.get(name, name)} {p:.0%}" for name, p in diagnosis["model_ranking"])
            st.write(f"**Trained model's top guesses:** {guesses}")
            st.write(
                f"**AI vision second opinion:** {DISEASE_NAMES.get(diagnosis['gemini_label'], diagnosis['gemini_label'])} "
                f"({diagnosis['agreement']} with the model)"
            )''',
)

# 5) when unsure, list the possible matches
replace_once(
    "the 'Possible match' lines in show_result",
    '''        if label in DISEASE_NAMES:
            st.write(f"Possible match (low confidence): **{DISEASE_NAMES[label]}**")
''',
    '''        candidates = diagnosis.get("candidates") or []
        if candidates:
            st.write(
                "Possible matches: "
                + ", ".join(f"**{DISEASE_NAMES.get(name, name)}** ({p:.0%})" for name, p in candidates)
            )
        elif label in DISEASE_NAMES:
            st.write(f"Possible match (low confidence): **{DISEASE_NAMES[label]}**")
''',
)

# 6) a short note when the trained model made the call
replace_once(
    "st.subheader(card.name) line in show_result",
    "    st.subheader(card.name)\n",
    '''    st.subheader(card.name)
    if diagnosis.get("decision") == "model":
        st.caption(
            f"Identified by the AgriLens trained model ({diagnosis['model_confidence']:.0%} sure), "
            "with an AI vision second opinion."
        )
''',
)

if problems:
    print("NOTHING WAS CHANGED. These parts of your app.py were not found as expected:")
    for name in problems:
        print("  -", name)
    sys.exit("Send this message to Claude and the patch will be adjusted to your file.")

try:
    compile(text, str(target), "exec")
except SyntaxError as error:
    sys.exit(f"The patched file would have a syntax error ({error}). NOTHING WAS CHANGED. Send this message to Claude.")

backup = target.with_name(target.name + ".bak")
shutil.copy(target, backup)
target.write_text(text, encoding="utf-8")
print(f"Done. {target} now uses the trained model. A backup of your old file is in {backup}.")
print("Next: put the 3 model files in the 'models' folder, run  pip install onnxruntime  and restart the app.")