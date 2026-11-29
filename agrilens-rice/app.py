"""AgriLens: rice problem helper (Streamlit app) with accounts and saved scan history.

Run locally with:  streamlit run app.py
"""
import hashlib
import time

import streamlit as st

import accounts
import history
from classifier import try_load_classifier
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
from pipeline import analyze

st.set_page_config(page_title="AgriLens", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --text-color: #203b31;
        --background-color: #f5f0e4;
        --secondary-background-color: #e8eee1;
        --primary-color: #2f7652;
        --agri-forest: #153d30;
        --agri-green: #2f7652;
        --agri-lime: #c5d978;
        --agri-sun: #f3c45f;
        --agri-coral: #e28d67;
        --agri-ink: #203b31;
        --agri-muted: #61766b;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 85% 4%, rgba(243, 196, 95, 0.20), transparent 30rem),
            #f5f0e4;
        color: var(--agri-ink);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1240px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #e8eee1;
        border-right: 1px solid #d5dfd1;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stRadio"] p,
    [data-testid="stRadio"] label {
        color: var(--agri-ink) !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--agri-forest) !important;
    }

    h1, h2, h3 {
        color: var(--agri-forest);
        letter-spacing: -0.025em;
    }

    .auth-hero {
        position: relative;
        overflow: hidden;
        min-height: 470px;
        padding: 2.4rem;
        border-radius: 30px;
        color: #fff9eb;
        background: linear-gradient(145deg, #1d5b42 0%, #153d30 68%, #102f26 100%);
        box-shadow: 0 24px 60px rgba(27, 63, 47, 0.18);
    }

    .auth-hero::before {
        content: "";
        position: absolute;
        top: -110px;
        right: -85px;
        width: 310px;
        height: 310px;
        border-radius: 50%;
        background: radial-gradient(circle at 38% 38%, #f6d783 0 23%, #e8a05f 24% 26%, #df8d68 27% 38%, rgba(197, 217, 120, 0.22) 39% 63%, transparent 64%);
        opacity: 0.94;
    }

    .auth-hero::after {
        content: "";
        position: absolute;
        right: -40px;
        bottom: -180px;
        width: 440px;
        height: 300px;
        border: 1px solid rgba(255, 249, 235, 0.14);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255, 249, 235, 0.035), 0 0 0 58px rgba(255, 249, 235, 0.025);
    }

    .auth-hero-content {
        position: relative;
        z-index: 1;
    }

    .auth-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 2.5rem;
        color: #fff9eb;
        font-size: 1.1rem;
        font-weight: 750;
        letter-spacing: 0.03em;
    }

    .auth-brand-mark {
        display: grid;
        width: 42px;
        height: 42px;
        place-items: center;
        border-radius: 14px;
        color: var(--agri-forest);
        background: var(--agri-sun);
        font-size: 1.4rem;
    }

    .auth-brand small {
        display: block;
        color: #c8d8c6;
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.15em;
    }

    .auth-kicker {
        margin: 0 0 0.8rem;
        color: var(--agri-lime);
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .auth-hero h1 {
        margin: 0;
        color: #fff9eb;
        font-size: clamp(2.35rem, 4vw, 3.5rem);
        line-height: 1.02;
        letter-spacing: -0.045em;
    }

    .auth-hero h1 em {
        color: var(--agri-sun);
        font-style: normal;
    }

    .auth-copy {
        max-width: 32rem;
        margin: 1rem 0 1.7rem;
        color: #d6e1d3;
        font-size: 1rem;
        line-height: 1.6;
    }

    .auth-benefits {
        display: grid;
        gap: 0.75rem;
    }

    .auth-benefit {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        color: #f5f3e7;
        font-size: 0.92rem;
    }

    .auth-benefit span {
        display: grid;
        width: 31px;
        height: 31px;
        flex: 0 0 31px;
        place-items: center;
        border-radius: 10px;
        color: var(--agri-forest);
        background: var(--agri-lime);
        font-size: 0.75rem;
        font-weight: 800;
    }

    .auth-languages {
        position: relative;
        z-index: 1;
        margin-top: 2rem;
        color: #c8d8c6;
        font-size: 0.78rem;
        letter-spacing: 0.03em;
    }

    .auth-languages strong {
        color: #fff9eb;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e5dfce;
        border-radius: 24px;
        background: #fffdf7;
        box-shadow: 0 18px 48px rgba(55, 66, 45, 0.09);
    }

    [data-testid="stForm"] {
        border: 0;
        padding: 0;
    }

    [data-testid="stTextInput"] input {
        border-radius: 12px;
        color: var(--agri-ink);
        background: #fff;
    }

    [data-testid="stWidgetLabel"] p,
    [data-testid="stTextInput"] label,
    [data-testid="stTextInput"] p {
        color: var(--agri-ink) !important;
    }

    [data-testid="stTextInput"] input:focus {
        border-color: var(--agri-green);
        box-shadow: 0 0 0 1px var(--agri-green);
    }

    [data-testid="stTextInputRootElement"] {
        border: 1px solid #d7dfd1 !important;
        border-radius: 12px;
        box-shadow: none !important;
    }

    [data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--agri-green) !important;
        box-shadow: 0 0 0 2px rgba(47, 118, 82, 0.14) !important;
    }

    [data-baseweb="input"] > div, [data-baseweb="select"] > div {
        border: 1px solid #d7dfd1 !important;
        border-radius: 12px;
        color: var(--agri-ink);
        background: #fff;
        box-shadow: none !important;
    }

    [data-testid="stRadio"] div[role="radiogroup"] {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.25rem;
        padding: 0.25rem;
        border-radius: 13px;
        background: #edf2e8;
    }

    [data-testid="stRadio"] div[role="radiogroup"] > label {
        justify-content: center;
        min-width: 0;
        padding: 0.55rem 0.3rem;
        border-radius: 10px;
        color: var(--agri-ink);
        white-space: nowrap;
    }

    [data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 0.88rem;
        white-space: nowrap;
    }

    [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        color: var(--agri-forest) !important;
        background: var(--agri-sun);
        box-shadow: 0 3px 8px rgba(21, 61, 48, 0.16);
    }

    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: var(--agri-forest) !important;
    }

    [data-testid="stTextInput"] button {
        color: var(--agri-green);
        background: #edf2e8;
    }

    [data-testid="stBaseButton-primary"] {
        min-height: 2.8rem;
        border: 1px solid #e8b44e !important;
        border-radius: 12px;
        color: var(--agri-forest) !important;
        background: linear-gradient(100deg, #f8d77f, #f0b949) !important;
        font-weight: 700;
    }

    [data-testid="stBaseButton-secondaryFormSubmit"] {
        min-height: 2.8rem;
        border: 1px solid #e8b44e !important;
        border-radius: 12px;
        color: var(--agri-forest) !important;
        background: linear-gradient(100deg, #f8d77f, #f0b949) !important;
        font-weight: 700;
    }

    [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
        border-color: #d9972f !important;
        color: var(--agri-forest) !important;
        background: #e9aa3d !important;
    }

    [data-testid="stBaseButton-primary"]:hover {
        border-color: #d9972f !important;
        background: #e9aa3d !important;
    }

    [data-testid="stFormSubmitButton"] button {
        width: 100%;
    }

    .st-key-auth-card {
        padding: 1.5rem;
        border: 1px solid #e5dfce;
        border-radius: 24px;
        background: #fffdf7;
        box-shadow: 0 18px 48px rgba(55, 66, 45, 0.09);
    }

    [data-testid="stBaseButton-secondary"] {
        border-color: #e3b75b;
        border-radius: 12px;
        color: #704b22;
        background: #fff8e6;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        border-color: #d9972f;
        color: var(--agri-forest);
        background: #fff0cb;
    }

    [data-testid="stFileUploader"] section {
        border: 1px dashed #91ae83;
        border-radius: 18px;
        background: #fbfdf6;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
        color: var(--agri-forest) !important;
    }

    [data-testid="stFileUploader"] [aria-label="Add files"] {
        color: var(--agri-forest) !important;
    }

    [data-testid="stFileUploader"] [aria-label="Add files"] span,
    [data-testid="stFileUploader"] [aria-label="Add files"] svg,
    [data-testid="stFileUploader"] [aria-label="Add files"] svg path {
        color: var(--agri-forest) !important;
        fill: var(--agri-forest) !important;
        stroke: var(--agri-forest) !important;
    }

    [data-testid="stAlert"], [data-testid="stExpander"] {
        border-radius: 14px;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--agri-muted) !important;
    }

    .dashboard-hero {
        position: relative;
        overflow: hidden;
        margin: 0 0 1.7rem;
        padding: 1.9rem 2.1rem;
        border-radius: 26px;
        color: #fff9eb;
        background: linear-gradient(110deg, #1d5b42, #153d30 72%);
        box-shadow: 0 16px 38px rgba(27, 63, 47, 0.15);
    }

    .dashboard-hero::after {
        content: "🌾";
        position: absolute;
        right: 2.4rem;
        bottom: -1.6rem;
        color: var(--agri-sun);
        font-size: 8rem;
        opacity: 0.82;
        transform: rotate(-12deg);
    }

    .dashboard-eyebrow {
        margin: 0 0 0.45rem;
        color: var(--agri-lime);
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .dashboard-hero h1 {
        position: relative;
        z-index: 1;
        margin: 0;
        color: #fff9eb;
        font-size: clamp(2rem, 3vw, 2.8rem);
        letter-spacing: -0.035em;
    }

    .dashboard-hero p {
        position: relative;
        z-index: 1;
        max-width: 42rem;
        margin: 0.65rem 0 0;
        color: #d6e1d3;
        line-height: 1.55;
    }

    .scan-steps {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.8rem 0 1.2rem;
    }

    .scan-step {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        min-height: 92px;
        padding: 1rem;
        border: 1px solid #e5dfce;
        border-radius: 18px;
        background: #fffdf7;
        box-shadow: 0 8px 22px rgba(55, 66, 45, 0.045);
    }

    .scan-step-number {
        display: grid;
        width: 34px;
        height: 34px;
        flex: 0 0 34px;
        place-items: center;
        border-radius: 12px;
        color: #173d30;
        background: var(--agri-lime);
        font-size: 0.75rem;
        font-weight: 800;
    }

    .scan-step:nth-child(2) .scan-step-number {
        background: var(--agri-sun);
    }

    .scan-step:nth-child(3) .scan-step-number {
        background: #f0b395;
    }

    .scan-step strong {
        display: block;
        margin: 0.1rem 0 0.25rem;
        color: var(--agri-forest);
        font-size: 0.9rem;
    }

    .scan-step small {
        display: block;
        color: var(--agri-muted);
        font-size: 0.78rem;
        line-height: 1.4;
    }

    @media (max-width: 850px) {
        .auth-hero {
            min-height: auto;
            padding: 1.7rem;
        }

        .auth-brand {
            margin-bottom: 1.5rem;
        }

        .scan-steps {
            grid-template-columns: 1fr;
        }
    }

    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1rem 0.8rem 2rem;
        }

        .auth-hero {
            padding: 1.4rem;
            border-radius: 22px;
        }

        .dashboard-hero {
            padding: 1.5rem;
        }

        .dashboard-hero::after {
            right: 0.7rem;
            font-size: 5rem;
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
    )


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


user = current_user()
if user:
    with st.sidebar:
        st.header("Field settings")
        language = st.selectbox("Advice language", LANGUAGES)
        st.caption("Rice support · unclear photos receive cautious, unverified guidance.")
        st.divider()

if not user:
    auth_intro, auth_form = st.columns([1.15, 0.85], gap="large", vertical_alignment="top")
    with auth_intro:
        st.markdown(
            """
            <section class="auth-hero">
              <div class="auth-hero-content">
                <div class="auth-brand">
                  <span class="auth-brand-mark">🌾</span>
                  <span>AgriLens<small>FIELD GUIDE · SRI LANKA</small></span>
                </div>
                <p class="auth-kicker">Rice plant health, made clearer</p>
                <h1>Grow with<br><em>confidence.</em></h1>
                <p class="auth-copy">A photo can be the first step to understanding what is happening in your field.</p>
                <div class="auth-benefits">
                  <div class="auth-benefit"><span>01</span>Share a rice leaf or grain-head photo.</div>
                  <div class="auth-benefit"><span>02</span>Get careful, practical next steps.</div>
                  <div class="auth-benefit"><span>03</span>Keep your scans with your account.</div>
                </div>
                <div class="auth-languages">Advice in <strong>English · Sinhala · Tamil</strong></div>
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )
    with auth_form:
        with st.container(key="auth-card"):
            st.subheader("Your field guide")
            st.caption("Log in or create an account to get started.")
            account_box()
    st.markdown(
        '<style>[data-testid="stSidebar"]{display:none!important;}</style>',
        unsafe_allow_html=True,
    )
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


@st.cache_resource
def get_classifier():
    return try_load_classifier()


classifier, classifier_note = get_classifier()
if classifier is None:
    st.sidebar.warning("Trained model not loaded, so AgriLens is using AI vision only. " + classifier_note)

save_history = bool(user) and st.session_state.get("save_history", True)


# ------------------------------------------------------------ result view
def show_details(diagnosis):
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
            st.write(f"**Confidence:** {diagnosis['confidence']}")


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
        candidates = diagnosis.get("candidates") or []
        if candidates:
            st.write(
                "Possible matches: "
                + ", ".join(f"**{DISEASE_NAMES.get(name, name)}** ({p:.0%})" for name, p in candidates)
            )
        elif label in DISEASE_NAMES:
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
    if diagnosis.get("note"):
        st.caption(diagnosis["note"])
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
    st.markdown(
        """
        <div class="scan-steps">
          <div class="scan-step"><span class="scan-step-number">01</span><div><strong>Add a photo</strong><small>One affected leaf or grain head.</small></div></div>
          <div class="scan-step"><span class="scan-step-number">02</span><div><strong>Let AgriLens look</strong><small>We check what is visible.</small></div></div>
          <div class="scan-step"><span class="scan-step-number">03</span><div><strong>Explore next steps</strong><small>Get guidance in your language.</small></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### Bring your plant into focus")
        st.caption("Choose a close, well-lit photo. JPG, PNG and WebP are supported.")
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


st.markdown(
    """
    <section class="dashboard-hero">
      <p class="dashboard-eyebrow">AgriLens · Field desk</p>
      <h1>A clearer view of your rice crop.</h1>
      <p>Upload a photo, explore careful guidance, and keep your field notes close by.</p>
    </section>
    """,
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
    if user:
        st.divider()
        account_box()