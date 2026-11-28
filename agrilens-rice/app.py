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

st.set_page_config(page_title="AgriLens", page_icon="🌾", layout="centered")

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
    st.subheader("Account")
    user = current_user()
    if user:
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
    st.caption("No account? You can use AgriLens as a guest, but guest scans are not saved.")


with st.sidebar:
    st.header("Settings")
    language = st.selectbox("Advice language", LANGUAGES)
    st.caption("Supported for now: rice. Unclear photos and other crops get cautious, unverified guidance.")
    st.divider()
    account_box()

user = current_user()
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
    photo = st.file_uploader(
        "Upload or take a photo of the affected rice leaf or grain head",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if not photo:
        st.info(
            "Tips for a good photo: one affected leaf or grain head, close up, in daylight, "
            "in focus, with the problem clearly visible."
        )
        if not user:
            st.caption("Log in from the left sidebar to save your scans and see them again later.")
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


st.title("🌾 AgriLens")
st.caption("Take a photo of a rice plant problem and get practical, sourced advice in your language.")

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
    st.subheader("Past scans")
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