"""AgriLens: rice problem helper (Streamlit app) with accounts and saved scan history.

Run locally with:  streamlit run app.py
"""
import hashlib
import time

import streamlit as st

import accounts
import history
from engine import (
    DEFAULT_MODEL,
    DISEASE_NAMES,
    LANGUAGES,
    SAFETY_NOTE,
    advice_from_card,
    diagnose,
    general_advice,
    load_cards,
    make_client,
    prepare_image,
    read_setting,
)

st.set_page_config(page_title="AgriLens", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --text-color: #20352a;
        --background-color: #f7f9f5;
        --secondary-background-color: #f0f5ef;
        --primary-color: #236344;
        --agri-green: #236344;
        --agri-green-dark: #17452f;
        --agri-green-soft: #eaf3ec;
        --agri-gold: #d7a64b;
        --agri-ink: #20352a;
        --agri-muted: #63766a;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 92% 0%, rgba(215, 166, 75, 0.10), transparent 32rem),
            #f7f9f5;
        color: var(--agri-ink);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    [data-testid="stSidebar"] {
        background: #f0f5ef;
        border-right: 1px solid #e0e9df;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stRadio"] p,
    [data-testid="stRadio"] label {
        color: var(--agri-ink) !important;
    }

    h1, h2, h3 {
        color: var(--agri-green-dark);
        letter-spacing: -0.025em;
    }

    .agri-eyebrow {
        color: var(--agri-green);
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        margin: 0 0 0.65rem;
        text-transform: uppercase;
    }

    .agri-lead {
        color: var(--agri-muted);
        font-size: 1.08rem;
        line-height: 1.65;
        max-width: 44rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.88);
        border-color: #e0e9df;
        border-radius: 18px;
        box-shadow: 0 12px 32px rgba(32, 53, 42, 0.045);
    }

    [data-testid="stForm"] {
        border: 0;
        padding: 0;
    }

    [data-testid="stTextInput"] input {
        background: #fff;
        color: var(--agri-ink);
        border-radius: 10px;
    }

    [data-testid="stTextInput"] input:focus {
        border-color: var(--agri-green);
        box-shadow: 0 0 0 1px var(--agri-green);
    }

    [data-baseweb="input"] > div, [data-baseweb="select"] > div {
        background: #fff;
        border-color: #cbd9ce;
        border-radius: 10px;
        color: var(--agri-ink);
    }

    [data-testid="stBaseButton-primary"] {
        background: var(--agri-green);
        border: 1px solid var(--agri-green);
        border-radius: 10px;
        font-weight: 650;
        min-height: 2.8rem;
    }

    [data-testid="stBaseButton-primary"]:hover {
        background: var(--agri-green-dark);
        border-color: var(--agri-green-dark);
    }

    [data-testid="stBaseButton-secondary"] {
        border-color: #cbd9ce;
        border-radius: 10px;
        color: var(--agri-green-dark);
    }

    [data-testid="stFileUploader"] section {
        background: #fbfdfb;
        border: 1px dashed #9bb9a2;
        border-radius: 14px;
    }

    [data-testid="stAlert"], [data-testid="stExpander"] {
        border-radius: 12px;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--agri-muted);
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--agri-muted) !important;
    }

    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem 1rem 2.5rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TIER_LABELS = {
    "verified": "Verified guidance",
    "reference": "Based on reference notes",
    "general": "General guidance (not verified)",
}


# ------------------------------------------------------------------ setup
def get_setting(name, default=None):
    """Streamlit Cloud keeps secrets in st.secrets; locally we also allow env vars."""
    try:
        return st.secrets[name]
    except Exception:  # noqa: BLE001
        return read_setting(name, default)


# Caching saves free-tier quota: the same photo or the same card never calls the AI twice.
@st.cache_data(show_spinner=False)
def cached_diagnosis(image_bytes, model_name, _client):
    return diagnose(_client, model_name, image_bytes, "image/jpeg")


@st.cache_data(show_spinner=False)
def cached_card_advice(disease_name, card_body, language, model_name, _client):
    return advice_from_card(_client, model_name, disease_name, card_body, language)


@st.cache_data(show_spinner=False)
def cached_general_advice(image_bytes, language, model_name, _client):
    return general_advice(_client, model_name, image_bytes, "image/jpeg", language)


def friendly_error(error):
    message = str(error)
    if "429" in message or "RESOURCE_EXHAUSTED" in message:
        return "The free AI limit has been reached for now. Please wait a minute and try again."
    if "API_KEY" in message or "API key" in message or "403" in message:
        return "The API key was rejected. Check GEMINI_API_KEY in your secrets."
    if "404" in message or "not found" in message.lower():
        return "The AI model name was not found. Run check_setup.py and update GEMINI_MODEL."
    return f"Something went wrong: {message}"


# ------------------------------------------------- login state + callbacks
def current_user():
    return st.session_state.get("user")


def log_in(username):
    st.session_state["user"] = username
    st.session_state.pop("viewing", None)


def log_out():
    for key in ("user", "viewing", "saved_keys", "result", "confirm_delete", "confirm_account_delete"):
        st.session_state.pop(key, None)


def open_scan(scan_id):
    st.session_state["viewing"] = scan_id


def start_new_scan():
    st.session_state.pop("viewing", None)


def delete_history():
    history.delete_scans(current_user())
    st.session_state.pop("viewing", None)
    st.session_state["confirm_delete"] = False


def delete_account():
    accounts.delete_account(current_user())
    log_out()


# ------------------------------------------------------- sidebar: top part
def account_box():
    user = current_user()
    if user:
        st.subheader("Account")
        st.write(f"Signed in as **{user}**")
        st.checkbox("Save my scans", value=True, key="save_history")
        st.button("Log out", on_click=log_out)
        return

    mode = st.radio("Account action", ["Log in", "Sign up"], horizontal=True, label_visibility="collapsed")
    with st.form("auth_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button(mode)
    if submitted:
        if mode == "Sign up":
            ok, message = accounts.create_user(username, password)
        else:
            ok, message = accounts.verify_user(username, password)
        if ok:
            log_in(accounts.normalize(username))
            st.rerun()
        else:
            time.sleep(1)  # slows down password guessing
            st.error(message)


with st.sidebar:
    st.header("Settings")
    language = st.selectbox("Advice language", LANGUAGES)
    st.caption("Supported for now: rice. Unclear photos and other crops get cautious, unverified guidance.")
    if current_user():
        st.divider()
        account_box()

user = current_user()
if not user:
    st.markdown('<p class="agri-eyebrow">🌾 AgriLens · Rice crop support</p>', unsafe_allow_html=True)
    auth_intro, auth_form = st.columns([1.15, 0.85], gap="large", vertical_alignment="top")
    with auth_intro:
        st.title("Rice crop support")
        st.markdown(
            '<p class="agri-lead">Get practical guidance for rice plant problems, '
            'in English, Sinhala or Tamil.</p>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown("#### How AgriLens helps")
            st.markdown(
                "- **Share a photo** of an affected rice leaf or grain head.\n"
                "- **Get careful guidance** based on what can be seen.\n"
                "- **Keep your scans** together in your account."
            )
    with auth_form:
        with st.container(border=True):
            st.subheader("Welcome")
            st.caption("Log in or create your account to continue.")
            account_box()
    st.stop()

api_key = get_setting("GEMINI_API_KEY")
if not api_key:
    st.error(
        "Missing GEMINI_API_KEY. Add it to .streamlit/secrets.toml (local) "
        "or to the app's Secrets (Streamlit Cloud)."
    )
    st.stop()

MODEL = get_setting("GEMINI_MODEL", DEFAULT_MODEL)


@st.cache_resource
def get_client(key):
    return make_client(key)


client = get_client(api_key)
cards = load_cards()

save_history = bool(user) and st.session_state.get("save_history", True)


# ------------------------------------------------------------ result view
def show_details(diagnosis):
    with st.expander("What the AI saw"):
        st.write(f"**Seen:** {diagnosis['visible_symptoms'] or 'n/a'}")
        st.write(f"**Why:** {diagnosis['reasoning'] or 'n/a'}")
        st.write(f"**Confidence:** {diagnosis['confidence']}  |  **Photo quality:** {diagnosis['photo_quality']}")


def show_source(card):
    if card.source_url:
        st.caption(f"Source: [{card.source_name}]({card.source_url})")
    elif card.source_name:
        st.caption(f"Source: {card.source_name}")


def show_result(diagnosis, image_bytes):
    """Shows the result on screen. Returns a record to save, or None if there is nothing to save."""
    label = diagnosis["disease"]
    confidence = diagnosis["confidence"]

    # Case 1: not a rice plant
    if not diagnosis["is_rice_plant"]:
        st.warning(
            "This does not look like a rice plant. AgriLens supports rice only for now. "
            "Please upload a clear photo of a rice leaf or grain head."
        )
        return None

    # Case 2: bad photo
    if diagnosis["photo_quality"] == "poor":
        st.warning(
            "The photo is not clear enough. Take a closer photo of one affected leaf in good "
            "daylight, hold the phone steady, and avoid shadows."
        )
        show_details(diagnosis)
        return None

    card = cards.get(label)

    # Case 3: not confident, so give cautious general guidance
    if label == "unsure" or confidence == "low" or card is None:
        if label in DISEASE_NAMES:
            st.write(f"Possible match (low confidence): **{DISEASE_NAMES[label]}**")
        st.warning(
            "AgriLens is not sure about this photo. The guidance below is general and "
            "NOT verified. Please confirm with an agricultural officer."
        )
        with st.spinner("Preparing general guidance..."):
            try:
                text = cached_general_advice(image_bytes, language, MODEL, client)
            except Exception as error:  # noqa: BLE001
                st.error(friendly_error(error))
                return None
        st.markdown(text)
        show_details(diagnosis)
        st.info(SAFETY_NOTE)
        title = f"{DISEASE_NAMES[label]} (possible)" if label in DISEASE_NAMES else "Unclear problem"
        return {
            "tier": "general",
            "label": label,
            "title": title,
            "confidence": confidence,
            "symptoms": diagnosis["visible_symptoms"],
            "advice": text,
            "source": "",
        }

    # Case 4: confident match with a card
    st.subheader(card.name)
    if card.verified:
        st.success("Verified guidance, written from the source listed below.")
    else:
        st.info("Guidance based on our reference notes (source check in progress).")

    with st.spinner("Writing advice..."):
        try:
            text = cached_card_advice(card.name, card.body, language, MODEL, client)
        except Exception as error:  # noqa: BLE001
            st.error(friendly_error(error))
            return None
    st.markdown(text)
    show_source(card)
    show_details(diagnosis)
    st.info(SAFETY_NOTE)
    source = card.source_name + (f" ({card.source_url})" if card.source_url else "")
    return {
        "tier": "verified" if card.verified else "reference",
        "label": label,
        "title": card.name,
        "confidence": confidence,
        "symptoms": diagnosis["visible_symptoms"],
        "advice": text,
        "source": source,
    }


# ------------------------------------------------------------- main pages
def scan_page():
    st.subheader("Check a rice plant")
    steps = st.columns(3, gap="medium")
    step_copy = (
        ("1 · Add a photo", "Choose a clear photo of one affected leaf or grain head."),
        ("2 · Analyze", "AgriLens checks the visible symptoms."),
        ("3 · Get guidance", "Read practical advice in your selected language."),
    )
    for column, (title, description) in zip(steps, step_copy):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(description)

    with st.container(border=True):
        st.markdown("#### Upload your photo")
        st.caption("For best results, use a close, well-lit photo. JPG, PNG and WebP are supported.")
        photo = st.file_uploader(
            "Choose or take a rice leaf or grain-head photo",
            type=["jpg", "jpeg", "png", "webp"],
        )

    if not photo:
        st.info(
            "Photo tip: keep one affected part in focus, close to the camera, and out of shadow."
        )
        return

    try:
        image_bytes, _ = prepare_image(photo.getvalue())
    except Exception:  # noqa: BLE001
        st.error("Sorry, this image could not be read. Please try a JPG or PNG photo.")
        return

    st.image(image_bytes, caption="Your photo", width=360)
    photo_id = hashlib.md5(image_bytes).hexdigest()

    if st.button("Analyze photo", type="primary"):
        with st.spinner("Looking at your photo..."):
            try:
                diagnosis = cached_diagnosis(image_bytes, MODEL, client)
            except Exception as error:  # noqa: BLE001
                st.error(friendly_error(error))
                return
        st.session_state["result"] = {"photo_id": photo_id, "diagnosis": diagnosis}

    result = st.session_state.get("result")
    if not (result and result["photo_id"] == photo_id):
        return

    record = show_result(result["diagnosis"], image_bytes)

    # Save once per photo and language (reruns must not create duplicates).
    if record and save_history:
        saved_keys = st.session_state.setdefault("saved_keys", set())
        key = f"{user}|{photo_id}|{language}"
        if key not in saved_keys:
            record["language"] = language
            try:
                history.add_scan(user, record, image_bytes)
                saved_keys.add(key)
            except Exception:  # noqa: BLE001
                st.caption("Could not save this scan to your history.")


def saved_scan_page(scan):
    st.button("Back to new scan", on_click=start_new_scan)
    st.subheader(scan["title"])
    st.caption(
        f"{history.format_time(scan['created_at'])}  |  Language: {scan['language']}  |  "
        f"{TIER_LABELS.get(scan['tier'], scan['tier'])}  |  Confidence: {scan['confidence']}"
    )
    if scan["thumbnail"]:
        st.image(scan["thumbnail"], width=240)
    st.markdown(scan["advice"])
    if scan["source"]:
        st.caption(f"Source: {scan['source']}")
    if scan["symptoms"]:
        with st.expander("What the AI saw"):
            st.write(scan["symptoms"])
    st.info(SAFETY_NOTE)


st.markdown('<p class="agri-eyebrow">🌾 AgriLens · Rice crop support</p>', unsafe_allow_html=True)
st.title("Understand what your rice plant needs.")
st.markdown(
    '<p class="agri-lead">Add a clear photo to receive practical guidance, '
    'with results and saved scans in your selected language.</p>',
    unsafe_allow_html=True,
)

viewing = st.session_state.get("viewing")
saved_scan = history.get_scan(user, viewing) if (user and viewing) else None
if saved_scan:
    saved_scan_page(saved_scan)
else:
    st.session_state.pop("viewing", None)
    scan_page()


# ----------------------------------------------- sidebar: past scans (last)
# This block runs AFTER the main page so a scan saved just now already appears in the list.
def sidebar_history():
    st.subheader("Your scan history")
    if not user:
        st.caption("Log in to save your scans and open them again later, even after restarting.")
        return

    st.button("New scan", on_click=start_new_scan)
    summaries = history.list_scan_summaries(user)
    if not summaries:
        st.caption("No saved scans yet. Analyze a photo and it will appear here.")
        return

    with st.container(height=320):
        for item in summaries:
            label = f"{history.format_short(item['created_at'])} · {item['title']}"
            st.button(label, key=f"scan_{item['id']}", on_click=open_scan, args=(item["id"],))

    with st.expander("Manage my data"):
        st.download_button(
            "Download history (CSV)",
            data=history.export_csv(user),
            file_name="agrilens_history.csv",
            mime="text/csv",
        )
        st.checkbox("Confirm: delete all my saved scans", key="confirm_delete")
        st.button(
            "Delete my scans",
            disabled=not st.session_state.get("confirm_delete", False),
            on_click=delete_history,
        )
        st.checkbox("Confirm: delete my account and scans", key="confirm_account_delete")
        st.button(
            "Delete my account",
            disabled=not st.session_state.get("confirm_account_delete", False),
            on_click=delete_account,
        )


with st.sidebar:
    st.divider()
    sidebar_history()