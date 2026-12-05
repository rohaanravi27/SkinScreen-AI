import streamlit as st
import sqlite3, hashlib, secrets, hmac, re, json, csv, io
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, date, timedelta
from collections import Counter

import pandas as pd
import altair as alt
from PIL import Image, ImageStat, ImageFilter, UnidentifiedImageError

from model import load_model, predict_image
from disease_info import get_disease_info, GENERAL_FAQS, MEDICAL_DISCLAIMER

# =====================================================
# 1. PAGE + PROJECT CONFIG
# =====================================================
BASE_DIR = Path(__file__).resolve().parent
APP_ICON = BASE_DIR / "skin_icon.png"

st.set_page_config(
    page_title="SkinScreen AI",
    page_icon=str(APP_ICON) if APP_ICON.exists() else "🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DATABASE_PATH = DATA_DIR / "users.db"
HASH_ITERATIONS = 310_000
MODEL_CLASSES = 46
MODEL_ARCHITECTURE = "Swin Transformer V2 Small"
MODEL_RESOLUTION = "224 × 224"
MAX_IMAGE_MB = 10
TEAL, TEAL_SOFT = "#0e7c86", "#8fd0d5"

# =====================================================
# 2. THEME (light + dark friendly)
# =====================================================
st.markdown("""
<style>
.block-container{padding-top:1.6rem;padding-bottom:2rem;max-width:1180px}
.hero{background:linear-gradient(135deg,#0f2a33 0%,#14505a 100%);color:#f2fbfb;
      border-radius:18px;padding:28px 32px;margin-bottom:20px}
.hero h1{color:#f2fbfb;font-size:2.05rem;margin:0 0 6px 0;padding:0}
.hero p{color:#c3e2e5;margin:0;font-size:1.02rem;line-height:1.5}
.card{border:1px solid rgba(127,127,127,.28);background:rgba(127,127,127,.07);
      border-radius:14px;padding:16px 18px;margin-bottom:12px}
.card h4{margin:0 0 4px 0}
.tip{border-left:4px solid #0e7c86;background:rgba(14,124,134,.10);
     border-radius:0 12px 12px 0;padding:11px 16px;margin-bottom:10px}
.muted{opacity:.72;font-size:.85rem}
.pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.8rem;font-weight:600;margin:2px 6px 2px 0}
.pill.ok{background:#d1f2e0;color:#0b5132}.pill.mid{background:#fdebc4;color:#7a4b00}
.pill.low{background:#fbd5d5;color:#8a1c1c}.pill.info{background:#d7ecf0;color:#0b4a52}
.result-name{font-size:1.7rem;font-weight:700;line-height:1.2;margin:2px 0 10px 0}
.meter{height:12px;border-radius:99px;background:rgba(127,127,127,.25);overflow:hidden}
.meter>div{height:100%;border-radius:99px;background:linear-gradient(90deg,#0e7c86,#34b3bd)}
.avatar{width:42px;height:42px;border-radius:50%;background:#0e7c86;color:#fff;
        display:flex;align-items:center;justify-content:center;font-weight:700}
[data-testid="stMetric"]{border:1px solid rgba(127,127,127,.28);border-radius:12px;padding:12px 14px}
div.stButton>button,div.stDownloadButton>button,div[data-testid="stFormSubmitButton"]>button{
  border-radius:10px;font-weight:600}
button[data-baseweb="tab"]{font-weight:600}
:focus-visible{outline:3px solid #0e7c86 !important;outline-offset:2px}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. DATABASE (unchanged logic)
# =====================================================
@contextmanager
def database_connection():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_database():
    """Create missing tables/indexes without deleting existing user data."""
    with database_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL,
            salt TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS screening_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            predicted_category TEXT NOT NULL, confidence REAL NOT NULL,
            top5_predictions TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id))""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_screening_user_date
            ON screening_history(user_id, created_at)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS lifestyle_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            diet TEXT, sleep TEXT, water TEXT, skincare TEXT, sun_exposure TEXT,
            physical_activity TEXT, suggestions TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id))""")


init_database()


def hash_password(password, salt):
    """PBKDF2-HMAC-SHA256, 310,000 iterations, hex-decoded salt."""
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                               bytes.fromhex(salt), HASH_ITERATIONS).hex()


def password_strength(pw):
    score = sum([len(pw) >= 8, len(pw) >= 12,
                 bool(re.search(r"[A-Z]", pw)) and bool(re.search(r"[a-z]", pw)),
                 bool(re.search(r"\d", pw)) and bool(re.search(r"[^A-Za-z0-9]", pw))])
    return score, ["Too weak", "Weak", "Fair", "Good", "Strong"][score]


def register_user(username, email, password):
    username, email = username.strip(), email.strip().lower()
    if not username:
        return False, "Username is required."
    if len(username) > 50:
        return False, "Username must not exceed 50 characters."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    if len(password) > 128:
        return False, "Password is too long."
    salt = secrets.token_bytes(16).hex()
    try:
        with database_connection() as conn:
            conn.execute("INSERT INTO users (username, email, password_hash, salt) VALUES (?, ?, ?, ?)",
                         (username, email, hash_password(password, salt), salt))
        return True, "Account created successfully!"
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."


def authenticate_user(email, password):
    email = email.strip().lower()
    with database_connection() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ? COLLATE NOCASE",
                            (email,)).fetchone()
    if user is None:
        st.session_state["login_diagnostic"] = "NO_MATCHING_EMAIL"
        return None
    try:
        # Password kept exactly as entered (no strip): spaces may be part of it.
        entered_hash = hash_password(password, user["salt"])
        stored_hash = str(user["password_hash"]).strip()
    except (ValueError, TypeError, AttributeError):
        st.session_state["login_diagnostic"] = "INVALID_STORED_CREDENTIAL_FORMAT"
        return None
    if not hmac.compare_digest(entered_hash, stored_hash):
        st.session_state["login_diagnostic"] = "PASSWORD_MISMATCH"
        return None
    st.session_state["login_diagnostic"] = "SUCCESS"
    return {"id": user["id"], "username": user["username"], "email": user["email"]}


def save_screening(user_id, predictions):
    if not predictions:
        raise ValueError("No prediction results available.")
    top = predictions[0]
    with database_connection() as conn:
        cur = conn.execute(
            """INSERT INTO screening_history (user_id, predicted_category, confidence, top5_predictions)
               VALUES (?, ?, ?, ?)""",
            (user_id, top["class_name"], float(top["confidence"]),
             json.dumps(predictions, ensure_ascii=False)))
        return cur.lastrowid


def get_screening_history(user_id):
    with database_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM screening_history WHERE user_id = ?
               ORDER BY datetime(created_at) DESC, id DESC""", (user_id,)).fetchall()
    history = []
    for row in rows:
        record = dict(row)
        try:
            parsed = json.loads(record["top5_predictions"])
            record["top5_predictions"] = parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            record["top5_predictions"] = []
        history.append(record)
    return history


def save_lifestyle_assessment(user_id, answers, suggestions):
    with database_connection() as conn:
        cur = conn.execute(
            """INSERT INTO lifestyle_history (user_id, diet, sleep, water, skincare,
               sun_exposure, physical_activity, suggestions)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, answers["diet"], answers["sleep"], answers["water"], answers["skincare"],
             answers["sun_exposure"], answers["physical_activity"],
             json.dumps(suggestions, ensure_ascii=False)))
        return cur.lastrowid


def get_lifestyle_history(user_id):
    with database_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM lifestyle_history WHERE user_id = ?
               ORDER BY datetime(created_at) DESC, id DESC""", (user_id,)).fetchall()
    return [dict(r) for r in rows]


@st.cache_resource
def get_model():
    return load_model()


for _k, _v in {"user": None, "latest_screening": None,
               "selected_image_key": None, "page": "Screen"}.items():
    st.session_state.setdefault(_k, _v)

# =====================================================
# 4. UI HELPERS
# =====================================================
def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def confidence_band(score):
    if score >= 70:
        return "ok", "Higher model score"
    if score >= 40:
        return "mid", "Moderate model score"
    return "low", "Low model score"


def image_quality_checks(image):
    notes = []
    gray = image.convert("L")
    brightness = ImageStat.Stat(gray).mean[0]
    sharpness = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]
    if min(image.size) < 200:
        notes.append(("low", "Low resolution: move closer or use a higher-quality photo"))
    if brightness < 60:
        notes.append(("mid", "Looks dark: try natural, even light"))
    elif brightness > 215:
        notes.append(("mid", "Looks overexposed: avoid glare or flash"))
    if sharpness < 40:
        notes.append(("mid", "May be blurry: hold steady and focus"))
    return notes or [("ok", "Image quality looks good")]


def score_chart(predictions):
    df = pd.DataFrame(predictions[:5])
    df["rank"] = range(1, len(df) + 1)
    df["confidence"] = df["confidence"].astype(float)
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=6, height=26)
            .encode(x=alt.X("confidence:Q", title="Model score (%)", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("class_name:N", sort=alt.EncodingSortField("rank"), title=None,
                            axis=alt.Axis(labelLimit=260)),
                    color=alt.condition(alt.datum.rank == 1, alt.value(TEAL), alt.value(TEAL_SOFT)),
                    tooltip=[alt.Tooltip("class_name:N", title="Category"),
                             alt.Tooltip("confidence:Q", title="Score (%)", format=".2f")])
            .properties(height=230))

# =====================================================
# 5. AUTH PAGE
# =====================================================
def authentication_page():
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        hero("SkinScreen AI", "Add a skin image, see how the model ranks dataset categories, "
                              "and read plain-language education for each one.")
        for icon, text in [("📷", "Upload a photo or use your camera"),
                           ("📊", "Compare the top 5 model predictions"),
                           ("📚", "Read category FAQs and when to seek care"),
                           ("🌿", "Log lifestyle habits and get general wellness tips"),
                           ("🗂️", "Keep a private history and export it")]:
            st.markdown(f'<div class="card" style="padding:10px 16px">{icon}&nbsp; {text}</div>',
                        unsafe_allow_html=True)
        st.warning(MEDICAL_DISCLAIMER)

    with right:
        login_tab, register_tab = st.tabs(["Log in", "Create account"])

        with login_tab:
            with st.form("login_form"):
                email = st.text_input("Email address", placeholder="you@example.com")
                password = st.text_input("Password", type="password")
                login_button = st.form_submit_button("Log in", type="primary", use_container_width=True)
            if login_button:
                if not email or not password:
                    st.error("Enter your email and password.")
                else:
                    user = authenticate_user(email, password)
                    if user:
                        st.session_state.update(user=user, latest_screening=None,
                                                selected_image_key=None, page="Screen")
                        st.rerun()
                    else:
                        d = st.session_state.get("login_diagnostic")
                        if d == "NO_MATCHING_EMAIL":
                            st.error("This email was not found in the database connected to this app.")
                            st.caption(f"Database file: {DATABASE_PATH}")
                        elif d == "PASSWORD_MISMATCH":
                            st.error("Account found, but the password does not match.")
                            st.info("Check capital letters, spaces and keyboard layout.")
                        elif d == "INVALID_STORED_CREDENTIAL_FORMAT":
                            st.error("The saved credential format could not be read. Your database was not changed.")
                        else:
                            st.error("Login could not be verified. Check the Streamlit terminal for errors.")

        with register_tab:
            name = st.text_input("Full name", key="reg_name")
            new_email = st.text_input("Email address", key="reg_email")
            new_pw = st.text_input("Create password", type="password", key="reg_pw",
                                   help="Use 12+ characters with letters, numbers and symbols.")
            if new_pw:
                score, label = password_strength(new_pw)
                st.progress(score / 4, text=f"Password strength: {label}")
            confirm_pw = st.text_input("Confirm password", type="password", key="reg_pw2")
            if confirm_pw and confirm_pw != new_pw:
                st.caption("⚠️ Passwords don't match yet.")
            if st.button("Create account", type="primary", use_container_width=True):
                if not all([name, new_email, new_pw, confirm_pw]):
                    st.error("Fill in all fields.")
                elif new_pw != confirm_pw:
                    st.error("Passwords do not match.")
                else:
                    ok, message = register_user(name, new_email, new_pw)
                    if ok:
                        st.success(message)
                        st.info("Your account is ready. Switch to Log in.")
                        st.toast("Account created", icon="✅")
                    else:
                        st.error(message)

# =====================================================
# 6. EDUCATION
# =====================================================
INFO_ALIASES = {"what_is_it": ("overview", "description"),
                "common_features": ("symptoms",),
                "causes": ("risk_factors",)}


def info_value(info, key):
    value = info.get(key)
    if not value:
        for alias in INFO_ALIASES.get(key, ()):
            value = info.get(alias)
            if value:
                break
    return value


def display_educational_information(category):
    info = get_disease_info(category)
    if not isinstance(info, dict):
        info = {}

    st.markdown(f"#### {category}")
    st.markdown('<div class="tip">This describes the dataset category. The model output does not '
                'confirm that a person has this condition.</div>', unsafe_allow_html=True)

    fields = [("what_is_it", "What is it?"), ("common_features", "Common features"),
              ("causes", "Possible factors"), ("prevention", "Prevention"),
              ("awareness", "Awareness"), ("when_to_seek_help", "When to seek help")]
    sections = [(label, info_value(info, key)) for key, label in fields]
    sections = [(label, text) for label, text in sections if text]

    if category == "No Definite Diagnosis":
        sections.insert(0, ("What does this mean?",
                            "The model did not identify a specific dataset category. This does not rule "
                            "out a skin condition. A qualified healthcare professional can assess "
                            "persistent or concerning findings."))

    medicines = info.get("medicines", [])
    note = info.get("medicine_note") or info.get("note", "")
    labels = [s[0] for s in sections] + ["Treatment references"]
    tabs = st.tabs(labels)
    for tab, (label, text) in zip(tabs, sections):
        with tab:
            (st.info if label == "When to seek help" else st.write)(text)
    with tabs[-1]:
        if medicines:
            st.write("Educational references from the project information file:")
            if isinstance(medicines, (list, tuple)):
                for m in medicines:
                    st.write(f"• {m}")
            else:
                st.write(medicines)
        else:
            st.write("No treatment-reference terms are available for this category.")
        if note:
            st.info(note)
        st.warning("These references are not treatment recommendations. Don't choose or use medicines "
                   "based on an AI prediction. Ask a qualified healthcare professional about care.")


def create_screening_report(screening):
    predictions = screening.get("predictions", [])
    category = predictions[0]["class_name"] if predictions else "N/A"
    info = get_disease_info(category)
    if not isinstance(info, dict):
        info = {}
    medicines = info.get("medicines", [])
    lines = ["SKINSCREEN AI - SCREENING SUMMARY", "=" * 50, "",
             f"Date and Time: {screening.get('display_time', 'N/A')}",
             f"User: {screening.get('username', 'N/A')}", "",
             "MODEL INFORMATION", "-" * 35,
             f"Architecture: {MODEL_ARCHITECTURE}", f"Input Resolution: {MODEL_RESOLUTION}",
             f"Output Categories: {MODEL_CLASSES}", "",
             "PREDICTION RESULTS", "-" * 35]
    for i, r in enumerate(predictions[:5], start=1):
        lines.append(f"{i}. {r['class_name']} - {float(r['confidence']):.2f}%")
    lines += ["", "CATEGORY-SPECIFIC INFORMATION", "-" * 35, f"Category: {category}", "",
              "What is it?", str(info_value(info, "what_is_it") or "Not available."), "",
              "Common features", str(info_value(info, "common_features") or "Not available."), "",
              "Medicine references (educational only)"]
    if medicines:
        lines += [f"- {m}" for m in medicines] if isinstance(medicines, (list, tuple)) else [str(medicines)]
    else:
        lines.append("No treatment-reference terms available.")
    lines += ["", str(info.get("medicine_note") or info.get("note") or ""), "",
              "IMPORTANT DISCLAIMER", "-" * 35, str(MEDICAL_DISCLAIMER), "",
              "Model confidence scores are not medical certainty.",
              "This report is for educational and research purposes only.",
              "Do not use this report to select medicines or treatments.",
              "Consult a qualified healthcare professional for skin concerns."]
    return "\n".join(lines)

# =====================================================
# 7. RESULTS
# =====================================================
def display_prediction_results(screening):
    predictions = screening.get("predictions", [])
    if not predictions:
        st.warning("No prediction results are available.")
        return
    top = predictions[0]
    score = float(top["confidence"])
    band, band_text = confidence_band(score)

    res_tab, learn_tab, report_tab = st.tabs(["📊 Results", "📚 Learn", "📥 Report"])

    with res_tab:
        c1, c2 = st.columns([1, 1.4], gap="large")
        with c1:
            st.markdown(f"""<div class="card">
                <div class="muted">Highest-ranked dataset category</div>
                <div class="result-name">{top['class_name']}</div>
                <div class="meter"><div style="width:{max(2, min(score, 100)):.0f}%"></div></div>
                <p style="margin:8px 0 6px 0"><b>{score:.1f}%</b> model score</p>
                <span class="pill {band}">{band_text}</span>
                <span class="pill info">Not a diagnosis</span></div>""", unsafe_allow_html=True)
            st.caption("The score is the model's softmax output, not the probability that a person "
                       "has the condition.")
        with c2:
            st.markdown("**Top 5 predictions**")
            st.altair_chart(score_chart(predictions), use_container_width=True)
        if score < 40:
            st.info("The model is not confident here. A clearer, well-lit, close-up photo may help, "
                    "but only a healthcare professional can assess a skin concern.")

    with learn_tab:
        names = [p["class_name"] for p in predictions[:5]]
        scores = {p["class_name"]: float(p["confidence"]) for p in predictions[:5]}
        choice = st.selectbox("Explore a category", names,
                              format_func=lambda n: f"{n} ({scores[n]:.1f}%)")
        display_educational_information(choice)

    with report_tab:
        st.write("Download a text summary of this screening.")
        report = create_screening_report(screening)
        st.download_button("⬇️ Download screening report", data=report,
                           file_name="SkinScreen_AI_Report.txt", mime="text/plain",
                           use_container_width=True)
        with st.expander("Preview report"):
            st.text(report)

    st.warning("SkinScreen AI is an experimental academic project. Its predicted category may be "
               "incorrect and is not a medical diagnosis.")

# =====================================================
# 8. SCREENING PAGE
# =====================================================
def run_analysis(image, user):
    with st.status("Analyzing image…", expanded=True) as status:
        try:
            st.write("Loading model")
            model, class_names = get_model()
            if len(class_names) != MODEL_CLASSES:
                raise ValueError(f"Expected {MODEL_CLASSES} model classes, but found {len(class_names)}.")
            st.write("Running classification")
            predictions = predict_image(model, class_names, image, top_k=5)
            if not predictions:
                raise ValueError("The model returned no predictions.")
            screening = {"predictions": predictions,
                         "display_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         "username": user["username"]}
            st.write("Saving to your history")
            saved = True
            try:
                screening["history_id"] = save_screening(user["id"], predictions)
            except sqlite3.Error as err:
                saved = False
                st.warning(f"Analysis completed, but history could not be saved: {err}")
            st.session_state.latest_screening = screening
            status.update(label="Analysis complete", state="complete", expanded=False)
            st.toast("Analysis complete" + ("" if saved else " (not saved)"), icon="✅" if saved else "⚠️")
        except FileNotFoundError as error:
            status.update(label="Model file not found", state="error")
            st.error(str(error))
            st.info("Confirm that model/swinv2_experiment3_best.pth exists inside your project folder.")
        except Exception as error:
            status.update(label="Analysis failed", state="error")
            st.error(f"Analysis failed: {error}")
            st.exception(error)


def screening_page(user):
    hero("Skin image screening", "Add a clear, well-lit photo. The model returns ranked dataset "
                                 "categories for education, not a diagnosis.")
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("1. Add an image")
        up_tab, cam_tab = st.tabs(["📁 Upload", "📷 Use camera"])
        with up_tab:
            uploaded = st.file_uploader("Upload JPG, JPEG or PNG", type=["jpg", "jpeg", "png"],
                                        key="screening_upload", label_visibility="collapsed")
        with cam_tab:
            captured = st.camera_input("Capture image", key="screening_camera",
                                       label_visibility="collapsed")
        with st.expander("Tips for a better photo"):
            st.markdown("- Use natural, even light; avoid flash glare.\n"
                        "- Fill the frame with the area of concern, in focus.\n"
                        "- Keep the camera steady about 10–20 cm away.\n"
                        "- Remove filters and avoid shadows.")

    selected = uploaded if uploaded is not None else captured

    with right:
        st.subheader("2. Check and analyze")
        if selected is None:
            st.session_state.selected_image_key = None
            st.markdown('<div class="card"><h4>No image yet</h4><p class="muted">Upload a photo or '
                        'take one with your camera to begin.</p></div>', unsafe_allow_html=True)
        elif selected.size > MAX_IMAGE_MB * 1024 * 1024:
            st.error(f"Choose an image smaller than {MAX_IMAGE_MB} MB.")
        else:
            try:
                image = Image.open(selected).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("This file can't be read. Choose a valid JPG, JPEG or PNG image.")
                return
            st.image(image, caption=f"{image.width} × {image.height}px", use_container_width=True)
            for level, note in image_quality_checks(image):
                st.markdown(f'<span class="pill {level}">{note}</span>', unsafe_allow_html=True)

            # Clear prior result when a different image is selected.
            key = f"{selected.name}:{selected.size}"
            if st.session_state.selected_image_key != key:
                st.session_state.selected_image_key = key
                st.session_state.latest_screening = None

            b1, b2 = st.columns([2, 1])
            if b1.button("🔍 Analyze image", type="primary", use_container_width=True):
                run_analysis(image, user)
            if b2.button("Clear results", use_container_width=True):
                st.session_state.latest_screening = None
                st.rerun()

    if st.session_state.latest_screening is not None:
        st.divider()
        st.caption(f"Screening from {st.session_state.latest_screening.get('display_time', '')}")
        display_prediction_results(st.session_state.latest_screening)

# =====================================================
# 9. HISTORY PAGE
# =====================================================
def history_page(user):
    hero("Screening history", "Review, filter and export your past model outputs.")
    history = get_screening_history(user["id"])
    if not history:
        st.markdown('<div class="card"><h4>No screenings yet</h4><p class="muted">Your results will '
                    'appear here after your first analysis.</p></div>', unsafe_allow_html=True)
        if st.button("Start a screening", type="primary"):
            st.session_state.page = "Screen"
            st.rerun()
        return

    for r in history:
        try:
            r["_date"] = datetime.strptime(r["created_at"][:10], "%Y-%m-%d").date()
        except (ValueError, TypeError):
            r["_date"] = None
    history = [r for r in history if r["_date"]]

    with st.expander("🔎 Search and filter", expanded=True):
        f1, f2 = st.columns([2, 1])
        with f1:
            picked = st.multiselect("Categories", sorted({r["predicted_category"] for r in history}),
                                    placeholder="All categories")
            query = st.text_input("Search by name").strip().lower()
        with f2:
            min_d, max_d = min(r["_date"] for r in history), date.today()
            dates = st.date_input("Date range", value=(max(min_d, max_d - timedelta(days=90)), max_d),
                                  min_value=min_d, max_value=max_d)
            min_score = st.slider("Minimum score (%)", 0, 100, 0)

    start, end = dates if isinstance(dates, tuple) and len(dates) == 2 else (min_d, max_d)
    filtered = [r for r in history
                if (not picked or r["predicted_category"] in picked)
                and (not query or query in r["predicted_category"].lower())
                and start <= r["_date"] <= end and float(r["confidence"]) >= min_score]
    if not filtered:
        st.info("No records match these filters. Widen the date range or clear the search.")
        return

    total = len(filtered)
    avg = sum(float(r["confidence"]) for r in filtered) / total
    counts = Counter(r["predicted_category"] for r in filtered)
    m1, m2, m3 = st.columns(3)
    m1.metric("Screenings", total)
    m2.metric("Average model score", f"{avg:.1f}%")
    m3.metric("Most frequent category", counts.most_common(1)[0][0])
    st.caption("These figures summarize model outputs only, not medical trends or diagnoses.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Categories**")
        cdf = pd.DataFrame(counts.most_common(8), columns=["Category", "Count"])
        st.altair_chart(alt.Chart(cdf).mark_bar(cornerRadiusEnd=5, color=TEAL)
                        .encode(x="Count:Q", y=alt.Y("Category:N", sort="-x", title=None),
                                tooltip=["Category", "Count"]).properties(height=240),
                        use_container_width=True)
    with c2:
        st.markdown("**Model score over time**")
        tdf = pd.DataFrame({"Time": pd.to_datetime([r["created_at"] for r in filtered]),
                            "Score": [float(r["confidence"]) for r in filtered],
                            "Category": [r["predicted_category"] for r in filtered]})
        st.altair_chart(alt.Chart(tdf).mark_line(point=True, color=TEAL)
                        .encode(x="Time:T", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100])),
                                tooltip=["Time", "Category", alt.Tooltip("Score:Q", format=".2f")])
                        .properties(height=240), use_container_width=True)

    st.subheader("Records")
    table = pd.DataFrame({"Date and time": [r["created_at"] for r in filtered],
                          "Category": [r["predicted_category"] for r in filtered],
                          "Model score": [float(r["confidence"]) for r in filtered]})
    st.dataframe(table, use_container_width=True, hide_index=True,
                 column_config={"Model score": st.column_config.ProgressColumn(
                     "Model score", min_value=0, max_value=100, format="%.1f%%")})

    st.subheader("Details")
    by_id = {r["id"]: r for r in filtered}
    chosen = st.selectbox("Choose a screening", list(by_id),
                          format_func=lambda i: f"{by_id[i]['created_at']} · {by_id[i]['predicted_category']}")
    rec = by_id[chosen]
    d1, d2 = st.columns([2, 1], gap="large")
    with d1:
        valid = [p for p in rec["top5_predictions"] if "class_name" in p and "confidence" in p]
        if valid:
            st.altair_chart(score_chart(valid), use_container_width=True)
    with d2:
        st.metric("Model score", f"{float(rec['confidence']):.1f}%")

    st.divider()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Date and Time", "Predicted Category", "Model Score", "Top 5 Predictions"])
    for r in filtered:
        top5 = "; ".join(f"{i.get('class_name', 'Unknown')}: {float(i.get('confidence', 0)):.2f}%"
                         for i in r["top5_predictions"])
        writer.writerow([r["created_at"], r["predicted_category"], f"{float(r['confidence']):.2f}%", top5])
    st.download_button("📥 Export filtered history (CSV)", data=buf.getvalue(),
                       file_name="SkinScreen_AI_History.csv", mime="text/csv", use_container_width=True)

# =====================================================
# 10. LIFESTYLE PAGE
# =====================================================
def build_lifestyle_suggestions(a):
    s = []
    if a["diet"] in ("Often skip meals", "Mostly processed / fast food"):
        s.append("Aim for regular, balanced meals with a variety of foods.")
    if a["sleep"] in ("Less than 5 hours", "5–6 hours"):
        s.append("Try to keep a consistent sleep routine and allow enough rest.")
    if a["water"] in ("Less than 3 glasses", "3–5 glasses"):
        s.append("Drink water regularly; individual needs vary with activity and climate.")
    if a["skincare"] == "No regular routine":
        s.append("A simple, gentle skincare routine is often easier to maintain.")
    if a["skincare"] == "Use many products":
        s.append("Avoid introducing several new skincare products at the same time.")
    if a["sun_exposure"] in ("2–3 hours", "More than 3 hours"):
        s.append("Use shade, protective clothing and suitable sunscreen when outdoors.")
    if a["physical_activity"] in ("Rarely", "1–2 days per week"):
        s.append("Consider comfortable, age-appropriate physical activity as part of daily life.")
    if not s:
        s.append("Continue your balanced habits and maintain a routine that works for you.")
    s.append("These are general wellness suggestions, not a diagnosis or skin treatment.")
    return s


def lifestyle_page(user):
    hero("Lifestyle assessment", "Record general habits and get basic wellness suggestions.")
    st.markdown('<div class="tip">For general awareness only. This questionnaire cannot identify the '
                'cause of a skin condition or replace medical advice.</div>', unsafe_allow_html=True)

    form_tab, history_tab = st.tabs(["📝 New assessment", "🕘 Previous assessments"])

    with form_tab:
        with st.form("lifestyle_assessment_form"):
            c1, c2 = st.columns(2, gap="large")
            with c1:
                diet = st.selectbox("🥗 Usual diet", ["Balanced / varied", "Mostly home-cooked",
                                                      "Often skip meals", "Mostly processed / fast food"])
                sleep = st.selectbox("😴 Typical sleep", ["Less than 5 hours", "5–6 hours",
                                                          "7–9 hours", "More than 9 hours"])
                water = st.selectbox("💧 Water intake", ["Less than 3 glasses", "3–5 glasses",
                                                         "6–8 glasses", "More than 8 glasses"])
            with c2:
                skincare = st.selectbox("🧴 Skincare routine", ["No regular routine", "Simple routine",
                                                               "Use many products"])
                sun_exposure = st.selectbox("☀️ Daily sunlight", ["Less than 1 hour", "1–2 hours",
                                                                  "2–3 hours", "More than 3 hours"])
                physical_activity = st.selectbox("🏃 Physical activity", ["Rarely", "1–2 days per week",
                                                                          "3–5 days per week", "Most days"])
            submitted = st.form_submit_button("Save assessment and get suggestions", type="primary",
                                              use_container_width=True)

        if submitted:
            answers = {"diet": diet, "sleep": sleep, "water": water, "skincare": skincare,
                       "sun_exposure": sun_exposure, "physical_activity": physical_activity}
            suggestions = build_lifestyle_suggestions(answers)
            try:
                save_lifestyle_assessment(user["id"], answers, suggestions)
                st.session_state.latest_lifestyle_suggestions = suggestions
                st.toast("Assessment saved", icon="✅")
            except sqlite3.Error as error:
                st.error(f"Could not save assessment: {error}")

        latest = st.session_state.get("latest_lifestyle_suggestions")
        if latest:
            st.subheader("General suggestions")
            for item in latest:
                st.markdown(f'<div class="tip">{item}</div>', unsafe_allow_html=True)

    with history_tab:
        records = get_lifestyle_history(user["id"])
        if not records:
            st.info("No lifestyle assessments saved yet. Complete one in the first tab.")
        for record in records:
            with st.expander(f"Assessment · {record['created_at']}"):
                a, b, c = st.columns(3)
                a.metric("Diet", record["diet"] or "—")
                b.metric("Sleep", record["sleep"] or "—")
                c.metric("Water", record["water"] or "—")
                a, b, c = st.columns(3)
                a.metric("Skincare", record["skincare"] or "—")
                b.metric("Sunlight", record["sun_exposure"] or "—")
                c.metric("Activity", record["physical_activity"] or "—")
                try:
                    items = json.loads(record["suggestions"] or "[]")
                except (json.JSONDecodeError, TypeError):
                    items = []
                for item in items:
                    st.markdown(f"• {item}")

# =====================================================
# 11. ABOUT PAGE
# =====================================================
def about_page():
    hero("About SkinScreen AI", "An academic deep learning project on skin-image classification "
                                "and health education.")
    t1, t2, t3, t4 = st.tabs(["Overview", "Privacy", "Disclaimer", "FAQ"])
    with t1:
        a, b, c = st.columns(3)
        a.metric("Architecture", "SwinV2 Small")
        b.metric("Input size", MODEL_RESOLUTION)
        c.metric("Categories", MODEL_CLASSES)
        st.write("A Swin Transformer V2 model trained on selected DermaCon-IN categories. Users can "
                 "upload an image, view the top-ranked categories, read educational information and "
                 "review saved model outputs.")
        st.markdown("**Features:** accounts · upload or camera · top 5 charts · category education · "
                    "filterable history · CSV export · reports · lifestyle assessment")
    with t2:
        st.markdown("- Account details and password hashes are stored in a local SQLite database.\n"
                    "- Screening results are linked to the logged-in user.\n"
                    "- Uploaded image files are not saved to the database.\n"
                    "- Screening history can be exported as CSV.")
        st.info("This app uses a local SQLite database. Before public deployment, review secure "
                "hosting, backups, access controls and privacy requirements.")
    with t3:
        st.warning(MEDICAL_DISCLAIMER)
    with t4:
        if isinstance(GENERAL_FAQS, dict):
            for q, a in GENERAL_FAQS.items():
                with st.expander(str(q)):
                    st.write(a)
        elif isinstance(GENERAL_FAQS, (list, tuple)):
            for item in GENERAL_FAQS:
                if isinstance(item, dict):
                    with st.expander(str(item.get("question") or item.get("q") or "Question")):
                        st.write(item.get("answer") or item.get("a") or "")
                else:
                    st.write(item)

# =====================================================
# 12. MAIN SHELL
# =====================================================
PAGES = {"Screen": "🔬 Image screening", "History": "📋 Screening history",
         "Lifestyle": "🌿 Lifestyle assessment", "About": "📖 About & privacy"}


def main_application():
    user = st.session_state.user
    with st.sidebar:
        initials = "".join(w[0] for w in user["username"].split()[:2]).upper() or "U"
        a, b = st.columns([1, 3])
        a.markdown(f'<div class="avatar">{initials}</div>', unsafe_allow_html=True)
        b.markdown(f"**{user['username']}**  \n<span class='muted'>{user['email']}</span>",
                   unsafe_allow_html=True)
        st.divider()
        st.radio("Navigate", list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed")
        st.divider()
        st.caption(f"Model: {MODEL_ARCHITECTURE}  \nCategories: {MODEL_CLASSES}")
        if st.button("Log out", use_container_width=True):
            st.session_state.update(user=None, latest_screening=None, selected_image_key=None, page="Screen")
            st.session_state.pop("latest_lifestyle_suggestions", None)
            st.rerun()

    {"Screen": lambda: screening_page(user), "History": lambda: history_page(user),
     "Lifestyle": lambda: lifestyle_page(user), "About": about_page}[st.session_state.page]()

    st.divider()
    st.caption("SkinScreen AI · Academic deep learning project")
    st.caption(MEDICAL_DISCLAIMER)


def main():
    if st.session_state.user is None:
        authentication_page()
    else:
        main_application()


if __name__ == "__main__":
    main()