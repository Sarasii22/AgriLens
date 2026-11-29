"""Adds the trained model to your app.py (MODEL FIRST) without touching your design.

Run it from the project folder:

    python apply_model_patch.py

It works in three situations and figures out which one by itself:
  - your app.py has no model yet            -> adds everything
  - your app.py has the EARLIER version     -> upgrades it to "model first"
  - your app.py is already up to date       -> does nothing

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
if "from pipeline import analyze" in text:
    sys.exit("This file is already up to date (the trained model comes first). Nothing to do.")

upgrading = "from classifier import try_load_classifier" in text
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


NEW_CAPTION = '''    if diagnosis.get("note"):
        st.caption(diagnosis["note"])
'''

if upgrading:
    # ---- upgrade from the earlier version
    replace_once("'from pipeline import combine' line", "from pipeline import combine\n", "from pipeline import analyze\n")
    replace_once(
        "the 'Identified by the trained model' note",
        '''    if diagnosis.get("decision") == "model":
        st.caption(
            f"Identified by the AgriLens trained model ({diagnosis['model_confidence']:.0%} sure), "
            "with an AI vision second opinion."
        )
''',
        NEW_CAPTION,
    )
else:
    # ---- fresh patch
    replace_once("import history line", "import history\n", "import history\nfrom classifier import try_load_classifier\n")
    replace_once("end of the engine import", "    read_setting,\n)\n", "    read_setting,\n)\nfrom pipeline import analyze\n")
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
    replace_once("st.subheader(card.name) line in show_result", "    st.subheader(card.name)\n", "    st.subheader(card.name)\n" + NEW_CAPTION)

# ---- both cases: the analysis step (model first) and the "What the AI saw" box
replace_block(
    "cached_diagnosis function",
    r"@st\.cache_data\(show_spinner=False\)\ndef cached_diagnosis\(.*?(?=\n+[^\s])",
    '''@st.cache_data(show_spinner=False)
def cached_diagnosis(image_bytes, model_name, _client):
    model_result = None
    if classifier is not None:
        try:
            model_result = classifier.predict(image_bytes)
        except Exception:  # noqa: BLE001
            model_result = None
    return analyze(
        model_result,
        lambda: diagnose(_client, model_name, image_bytes, "image/jpeg"),     # AI vision is only asked when needed
        threshold=classifier.threshold if classifier is not None else 1.0,
        trust_without_check=getattr(classifier, "trust_without_check", 0.90),
        use_gemini_fallback=getattr(classifier, "use_gemini_fallback", True),
    )''',
)
replace_block(
    "show_details function",
    r"def show_details\(diagnosis\):.*?(?=\n+[^\s])",
    '''def show_details(diagnosis):
    with st.expander("What the AI saw"):
        if diagnosis.get("model_used"):
            guesses = ", ".join(f"{DISEASE_NAMES.get(name, name)} {p:.0%}" for name, p in diagnosis["model_ranking"])
            st.write(f"**Trained model's top guesses:** {guesses}")
        if diagnosis.get("gemini_called"):
            st.write(f"**Plant part:** {diagnosis.get('plant_part', 'n/a')}")
            st.write(f"**Seen:** {diagnosis['visible_symptoms'] or 'n/a'}")
            st.write(f"**Why:** {diagnosis['reasoning'] or 'n/a'}")
            st.write(f"**Confidence:** {diagnosis['confidence']}  |  **Photo quality:** {diagnosis['photo_quality']}")
            if diagnosis.get("model_used"):
                st.write(
                    f"**AI vision opinion:** {DISEASE_NAMES.get(diagnosis['gemini_label'], diagnosis['gemini_label'])} "
                    f"({diagnosis['agreement']} with the trained model)"
                )
        else:
            st.write("**AI vision:** not needed, because the trained model was sure.")
            st.write(f"**Confidence:** {diagnosis['confidence']}")''',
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
what = "upgraded to MODEL FIRST" if upgrading else "now uses the trained model (MODEL FIRST)"
print(f"Done. {target} {what}. A backup of your old file is in {backup}.")
print("Next: make sure the 3 model files are in the 'models' folder and onnxruntime is installed, then restart the app.")