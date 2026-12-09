import io
import json
import random
import re
import time

import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS
from pypdf import PdfReader

st.set_page_config(page_title="Sweet Study Notebook", page_icon="🍓", layout="wide")

CSS = """
<style>
.stApp { background: linear-gradient(180deg, #bfe6ff 0%, #e8f6ff 45%, #ffffff 100%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #dff1ff; }
h1, h2, h3 { color: #1b6ca8 !important; }
.hero { text-align: center; padding-top: 3vh; }
.hero h1 { font-size: 3rem; margin-bottom: 0; }
.hero p { color: #4a7fa5; font-size: 1.15rem; }

/* candy buttons */
.stButton > button, .stDownloadButton > button {
  border: 3px solid #fff; border-radius: 999px; color: #fff; font-weight: 800;
  background: linear-gradient(135deg, #ff8fb1, #ff9f68);
  box-shadow: 0 6px 14px rgba(255, 120, 150, .35); padding: .55rem 1.4rem;
  transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-3px) rotate(-1.5deg) scale(1.04); color: #fff; border-color: #fff;
  box-shadow: 0 10px 20px rgba(255, 120, 150, .5);
}
.stButton > button p, .stDownloadButton > button p { font-weight: 800; }
.st-key-btn_cards button { background: linear-gradient(135deg, #c79bff, #ff8fd8); }
.st-key-btn_quiz button { background: linear-gradient(135deg, #ffd45e, #ff9f68); }
.st-key-btn_map button { background: linear-gradient(135deg, #7be0c3, #5fb8ff); }
.st-key-btn_audio button { background: linear-gradient(135deg, #ff7e7e, #ffb36b); }
.st-key-btn_check button { background: linear-gradient(135deg, #8e6bff, #5fb8ff); }

/* sky-blue sliders */
[data-baseweb="slider"] div[role="slider"] { background-color: #4fb3ff !important; border-color: #fff !important; }
[data-baseweb="slider"] [data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] { color: #1b6ca8 !important; }
[data-baseweb="slider"] > div > div > div { background: linear-gradient(90deg, #4fb3ff, #9fd8ff) !important; }

/* feature bubbles */
[class*="st-key-bub_"] button {
  width: 118px; height: 118px; border-radius: 50%; padding: 6px;
  background: radial-gradient(circle at 30% 25%, #ffffff 0%, #bfe6ff 45%, #6cc0ff 100%);
  color: #14507f; border: 3px solid #fff; box-shadow: 0 8px 18px rgba(80, 160, 230, .45);
  animation: floaty 3.2s ease-in-out infinite;
}
[class*="st-key-bub_"] button p { color: #14507f; font-weight: 800; line-height: 1.25; }
[class*="st-key-bub_"], [class*="st-key-bub_"] > div { display: flex; justify-content: center; width: 100%; }
.st-key-bub_cards button { animation-delay: .4s; }
.st-key-bub_quiz button { animation-delay: .8s; }
.st-key-bub_map button { animation-delay: 1.2s; }
.st-key-bub_audio button { animation-delay: 1.6s; }
@keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-9px); } }

/* strawberry start button */
.st-key-start, .st-key-start > div { display: flex; justify-content: center; width: 100%; margin-top: 1.5rem; }
.st-key-start button {
  position: relative; width: 190px; height: 215px; border: none; padding: 0; overflow: visible;
  border-radius: 50% 50% 46% 46% / 38% 38% 62% 62%;
  background:
    radial-gradient(ellipse 3px 6px at 25% 58%, #ffe58a 90%, transparent),
    radial-gradient(ellipse 3px 6px at 70% 62%, #ffe58a 90%, transparent),
    radial-gradient(ellipse 3px 6px at 45% 80%, #ffe58a 90%, transparent),
    radial-gradient(ellipse 3px 6px at 78% 38%, #ffe58a 90%, transparent),
    radial-gradient(ellipse 3px 6px at 20% 35%, #ffe58a 90%, transparent),
    radial-gradient(circle at 32% 25%, #ff7d8d, #e0143c 70%);
  box-shadow: 0 14px 30px rgba(224, 20, 60, .4);
  animation: strawbounce 1.7s ease-in-out infinite;
}
.st-key-start button::before {
  content: "🌿"; position: absolute; top: -34px; left: 50%; transform: translateX(-50%);
  font-size: 2.4rem;
}
.st-key-start button:hover { transform: scale(1.08) rotate(-3deg); }
.st-key-start button p { font-size: 1.7rem; font-weight: 900; color: #fff; text-shadow: 0 2px 4px rgba(0,0,0,.25); }
@keyframes strawbounce { 0%,100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-14px) scale(1.04); } }

/* falling stars */
.star { position: fixed; top: -60px; z-index: 9999; pointer-events: none; animation: fall linear forwards; }
@keyframes fall { to { transform: translateY(115vh) rotate(360deg); } }
</style>
"""

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
BLOCKED_WORDS = ["image", "tts", "live", "audio", "embedding", "robotics", "omni", "preview"]
PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
MAX_SOURCE_CHARS = 400_000

SOURCE_RULES = (
    "Use ONLY the sources provided below. Do not use any outside facts or prior knowledge. "
    "Sources are tagged like [Source: file name | Page N]. When you cite, write (file name, page N)."
)

QUIZ_NOTE = "Pick the best answer for each question, then press Check answers."

# ----------------------------------------------------------------------------
# Gemini client + model list
# ----------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource(show_spinner=False)
def list_models():
    """Return usable flash models. Raises on failure so a failure is not cached."""
    client = get_client()
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" not in actions:
            continue
        name = (m.name or "").replace("models/", "")
        low = name.lower()
        if "flash" not in low:
            continue
        if any(word in low for word in BLOCKED_WORDS):
            continue
        if name not in names:
            names.append(name)
    first = [p for p in PREFERRED_MODELS if p in names]
    rest = sorted(n for n in names if n not in first)
    return first + rest


def friendly_error(raw):
    raw = raw or ""
    up = raw.upper()
    if "429" in raw or "RESOURCE_EXHAUSTED" in up:
        return "The free quota for this model is used up. Please pick another model in the sidebar and try again."
    if "503" in raw or "UNAVAILABLE" in up:
        return "Gemini is busy right now. Please wait a moment and try again."
    if "404" in raw or "NOT_FOUND" in up:
        return "That model was not found for your API key. Please pick another model in the sidebar."
    return "Something went wrong while talking to Gemini. Please try again. (" + raw[:200] + ")"


def generate(prompt, as_json=False):
    """Call Gemini. Returns (text, error). Never raises."""
    try:
        client = get_client()
        models = list_models()
    except Exception as e:  # noqa: BLE001
        return None, friendly_error(str(e))

    selected = st.session_state.get("model")
    order = [selected] if selected else []
    order += [m for m in models if m != selected][:2]
    if not order:
        return None, "No Gemini models are available for your API key."

    config = None
    if as_json:
        config = types.GenerateContentConfig(response_mime_type="application/json")

    last_error = ""
    for model in order:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=config)
                text = resp.text
                if text and text.strip():
                    return text, None
                last_error = "Empty response from the model."
                break
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
                if ("503" in last_error or "UNAVAILABLE" in last_error.upper()) and attempt == 0:
                    time.sleep(3)
                    continue
                break
    return None, friendly_error(last_error)


def parse_json(text):
    """Strip ```json fences and parse. Returns (data, error)."""
    if not text:
        return None, "The model returned nothing."
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError:
        return None, "I could not read the model's answer as JSON. Please try again."


def generate_json(prompt):
    text, err = generate(prompt, as_json=True)
    if err:
        return None, err
    return parse_json(text)


def as_list(data):
    """If the model wrapped the list in an object, pull the first list out."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return v
    return None


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------


def reset_results():
    st.session_state.chat = []
    st.session_state.summary = None
    st.session_state.cards = None
    st.session_state.quiz = None
    st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1
    st.session_state.quiz_checked = False
    st.session_state.mindmap = None
    st.session_state.audio_script = None
    st.session_state.audio_bytes = None
    st.session_state.audio_error = None


def init_state():
    defaults = {
        "stage": "intro",
        "feature": None,
        "files_key": None,
        "sources_text": "",
        "chat": [],
        "summary": None,
        "cards": None,
        "quiz": None,
        "quiz_id": 0,
        "quiz_checked": False,
        "mindmap": None,
        "audio_script": None,
        "audio_bytes": None,
        "audio_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def read_pdfs(files):
    parts = []
    problems = []
    for f in files:
        try:
            reader = PdfReader(io.BytesIO(f.getvalue()))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:  # noqa: BLE001
                    pass
            found_text = False
            for i, page in enumerate(reader.pages, start=1):
                try:
                    text = (page.extract_text() or "").strip()
                except Exception:  # noqa: BLE001
                    text = ""
                if text:
                    found_text = True
                    parts.append(f"[Source: {f.name} | Page {i}]\n{text}")
            if not found_text:
                problems.append(f"No readable text found in {f.name} (it may be a scanned PDF).")
        except Exception:  # noqa: BLE001
            problems.append(f"Could not read {f.name}.")
    full = "\n\n".join(parts)
    truncated = False
    if len(full) > MAX_SOURCE_CHARS:
        full = full[:MAX_SOURCE_CHARS]
        truncated = True
    return full, problems, truncated


# ----------------------------------------------------------------------------
# Mind map helpers
# ----------------------------------------------------------------------------
LEVEL_COLORS = ["#F4B6C2", "#FFE5B4", "#CDE7C4", "#D6E4F5"]
MAX_CHILDREN = {0: 6, 1: 4}  # level -> max children; deeper levels get none


def clean_label(text):
    return str(text).replace('"', "'").replace("\\", "/").replace("\n", " ").strip()


def tree_to_dot(tree):
    lines = [
        "digraph G {",
        "rankdir=LR;",
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#8a6d5b"];',
        'edge [color="#8a6d5b"];',
    ]
    counter = [0]

    def walk(node, level, parent_id):
        node_id = f"n{counter[0]}"
        counter[0] += 1
        color = LEVEL_COLORS[min(level, len(LEVEL_COLORS) - 1)]
        label = clean_label(node.get("title", "")) or "..."
        lines.append(f'{node_id} [label="{label}", fillcolor="{color}"];')
        if parent_id is not None:
            lines.append(f"{parent_id} -> {node_id};")
        limit = MAX_CHILDREN.get(level, 0)
        children = node.get("children") or []
        for child in children[:limit]:
            if isinstance(child, dict):
                walk(child, level + 1, node_id)

    walk(tree, 0, None)
    lines.append("}")
    return "\n".join(lines)


def tree_to_outline(tree):
    out = []

    def walk(node, level):
        out.append("    " * level + "- " + clean_label(node.get("title", "")))
        limit = MAX_CHILDREN.get(level, 0)
        for child in (node.get("children") or [])[:limit]:
            if isinstance(child, dict):
                walk(child, level + 1)

    walk(tree, 0)
    return "\n".join(out)


# ----------------------------------------------------------------------------
# Audio helper
# ----------------------------------------------------------------------------


def build_audio(script):
    buf = io.BytesIO()
    for turn in script:
        speaker = str(turn.get("speaker", "Alex")).strip()
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        tld = "co.uk" if speaker.lower() == "sam" else "com"
        gTTS(text=text, lang="en", tld=tld).write_to_fp(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Start of the app
# ----------------------------------------------------------------------------
init_state()
st.markdown(CSS, unsafe_allow_html=True)

# ---- Stage 1: strawberry start screen -------------------------------------
if st.session_state.stage == "intro":
    st.markdown(
        '<div class="hero"><h1>🍓 Sweet Study Notebook 🍩</h1>'
        "<p>Turn your PDFs into chats, flashcards, quizzes, mind maps and podcasts.</p></div>",
        unsafe_allow_html=True,
    )
    if st.button("😊 Start", key="start"):
        st.session_state.stage = "falling"
        st.rerun()
    st.stop()

# ---- Stage 2: falling stars -----------------------------------------------
if st.session_state.stage == "falling":
    stars = ""
    for _ in range(45):
        left = random.randint(0, 98)
        size = random.randint(18, 40)
        delay = round(random.uniform(0, 1.6), 2)
        dur = round(random.uniform(1.6, 2.8), 2)
        icon = random.choice(["⭐", "🌟", "✨", "⭐"])
        stars += (
            f'<div class="star" style="left:{left}vw;font-size:{size}px;'
            f'animation-duration:{dur}s;animation-delay:{delay}s">{icon}</div>'
        )
    st.markdown(
        '<div class="hero"><h1>✨ Getting your notebook ready... ✨</h1></div>' + stars,
        unsafe_allow_html=True,
    )
    time.sleep(3.6)
    st.session_state.stage = "main"
    st.rerun()

# ---- Stage 3: upload ------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>🍓 Sweet Study Notebook 🍩</h1></div>',
    unsafe_allow_html=True,
)
with st.expander("📎 Upload file", expanded=not st.session_state.get("pdfs")):
    uploaded = st.file_uploader(
        "Upload your PDF files here", type=["pdf"], accept_multiple_files=True, key="pdfs"
    )

if not uploaded:
    st.info("🍪 Upload one or more PDF files to begin.")
    st.stop()

try:
    _ = st.secrets["GEMINI_API_KEY"]
except Exception:  # noqa: BLE001
    st.error("GEMINI_API_KEY is missing. Add it under Streamlit Cloud: Settings → Secrets.")
    st.stop()

try:
    available_models = list_models()
except Exception as e:  # noqa: BLE001
    st.error(friendly_error(str(e)))
    st.stop()

if not available_models:
    st.error("No usable Gemini flash models were found for your API key.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    st.selectbox("Model", available_models, key="model")
    st.success(f"Loaded {len(uploaded)} file(s)")

files_key = tuple((f.name, f.size) for f in uploaded)
if files_key != st.session_state.files_key:
    with st.spinner("Reading your PDFs..."):
        text, problems, truncated = read_pdfs(uploaded)
    st.session_state.files_key = files_key
    st.session_state.sources_text = text
    reset_results()
    st.session_state.read_problems = problems
    st.session_state.read_truncated = truncated

for p in st.session_state.get("read_problems", []):
    st.warning(p)
if st.session_state.get("read_truncated"):
    st.warning("Your files are very long, so only the first part is used.")

if not st.session_state.sources_text.strip():
    st.error("I could not find any readable text in the uploaded files.")
    st.stop()

SOURCES = st.session_state.sources_text

# ---- Stage 4: feature bubbles ---------------------------------------------
FEATURES = [
    ("chat", "💬", "Chat"),
    ("summary", "📝", "Summary"),
    ("cards", "🃏", "Flashcards"),
    ("quiz", "❓", "Quiz"),
    ("map", "🧠", "Mind map"),
    ("audio", "🎧", "Audio"),
]
st.markdown("### 🫧 What would you like to create?")
bubble_cols = st.columns(len(FEATURES))
for col, (key, emoji, name) in zip(bubble_cols, FEATURES):
    with col:
        if st.button(f"{emoji} {name}", key=f"bub_{key}"):
            st.session_state.feature = key
            st.rerun()

feature = st.session_state.feature
if feature is None:
    st.info("👆 Tap a bubble to start.")
    st.stop()

st.markdown(
    f"<style>.st-key-bub_{feature} button {{ border-color: #ff8fb1 !important; "
    "box-shadow: 0 0 0 4px #ffd0df, 0 8px 18px rgba(255,120,150,.5) !important; }</style>",
    unsafe_allow_html=True,
)
st.divider()

# ---------------------------- Chat ------------------------------------------
if feature == "chat":
    if not st.session_state.chat:
        st.caption("Ask anything about your files using the box at the bottom of the page.")
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ---------------------------- Summary ---------------------------------------
if feature == "summary":
    if st.button("🍩 Generate summary", key="btn_summary"):
        prompt = (
            f"{SOURCE_RULES}\n\n"
            "Write a study summary with exactly these three sections, in Markdown:\n"
            "## Overview (a short paragraph)\n"
            "## Key points (bullet list)\n"
            "## Important terms (bullet list: term - short meaning)\n"
            "Add page citations like (file name, page N) in the sections.\n\n"
            f"SOURCES:\n{SOURCES}"
        )
        with st.spinner("Writing the summary..."):
            text, err = generate(prompt)
        if err:
            st.error(err)
        else:
            st.session_state.summary = text
    if st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button(
            "Download summary (.txt)",
            data=st.session_state.summary,
            file_name="summary.txt",
            mime="text/plain",
            key="dl_summary",
        )

# ---------------------------- Flashcards ------------------------------------
if feature == "cards":
    n_cards = st.slider("Number of cards", 2, 20, 8, key="n_cards")
    if st.button("🍪 Generate flashcards", key="btn_cards"):
        prompt = (
            f"{SOURCE_RULES}\n\n"
            f"Create {n_cards} study flashcards. Return ONLY a JSON array like "
            '[{"front": "question or term", "back": "answer or meaning"}]. '
            "Keep the front short and the back clear.\n\n"
            f"SOURCES:\n{SOURCES}"
        )
        with st.spinner("Making flashcards..."):
            data, err = generate_json(prompt)
        if err:
            st.error(err)
        else:
            items = as_list(data)
            cards = []
            for it in items or []:
                if isinstance(it, dict) and it.get("front") and it.get("back"):
                    cards.append({"front": str(it["front"]), "back": str(it["back"])})
            if cards:
                st.session_state.cards = cards
            else:
                st.error("The model did not return usable flashcards. Please try again.")
    if st.session_state.cards:
        for i, card in enumerate(st.session_state.cards, start=1):
            with st.expander(f"{i}. {card['front']}"):
                st.write(card["back"])

# ---------------------------- Quiz ------------------------------------------
if feature == "quiz":
    n_q = st.slider("Number of questions", 2, 15, 5, key="n_q")
    if st.button("🍬 Generate quiz", key="btn_quiz"):
        prompt = (
            f"{SOURCE_RULES}\n\n"
            f"Create {n_q} multiple-choice questions. Return ONLY a JSON array like "
            '[{"question": "...", "options": ["A", "B", "C", "D"], "answer": 0, "explanation": "..."}]. '
            'Each question has exactly 4 options. "answer" is the index (0-3) of the correct option.\n\n'
            f"SOURCES:\n{SOURCES}"
        )
        with st.spinner("Writing quiz questions..."):
            data, err = generate_json(prompt)
        if err:
            st.error(err)
        else:
            questions = []
            for it in as_list(data) or []:
                try:
                    opts = [str(o) for o in it["options"]]
                    ans = int(it["answer"])
                    if len(opts) == 4 and 0 <= ans <= 3 and it.get("question"):
                        questions.append(
                            {
                                "question": str(it["question"]),
                                "options": opts,
                                "answer": ans,
                                "explanation": str(it.get("explanation", "")),
                            }
                        )
                except (KeyError, TypeError, ValueError):
                    continue
            if questions:
                st.session_state.quiz = questions
                st.session_state.quiz_id += 1
                st.session_state.quiz_checked = False
            else:
                st.error("The model did not return a usable quiz. Please try again.")

    if st.session_state.quiz:
        quiz = st.session_state.quiz
        checked = st.session_state.quiz_checked
        qid = st.session_state.quiz_id
        if not checked:
            st.caption(QUIZ_NOTE)
        score = 0
        for i, q in enumerate(quiz):
            choice = st.radio(
                f"**{i + 1}. {q['question']}**",
                q["options"],
                index=None,
                key=f"q{qid}_{i}",
                disabled=checked,
            )
            if checked:
                correct_text = q["options"][q["answer"]]
                if choice == correct_text:
                    score += 1
                    st.success("Correct! " + q["explanation"])
                elif choice is None:
                    st.error(f"Not answered. Correct answer: {correct_text}. {q['explanation']}")
                else:
                    st.error(f"Wrong. Correct answer: {correct_text}. {q['explanation']}")
        if checked:
            st.subheader(f"Your score: {score} / {len(quiz)}")
        elif st.button("🍰 Check answers", key="btn_check"):
            st.session_state.quiz_checked = True
            st.rerun()

# ---------------------------- Mind map --------------------------------------
if feature == "map":
    if st.button("🍭 Generate mind map", key="btn_map"):
        prompt = (
            f"{SOURCE_RULES}\n\n"
            "Create a mind map of the sources. Return ONLY a JSON tree like "
            '{"title": "Main topic", "children": [{"title": "Branch", "children": [{"title": "Point"}]}]}. '
            "Rules: at most 6 branches under the main topic, at most 4 sub-points under each branch, "
            "3 levels in total, and every title under 6 words.\n\n"
            f"SOURCES:\n{SOURCES}"
        )
        with st.spinner("Drawing the mind map..."):
            data, err = generate_json(prompt)
        if err:
            st.error(err)
        elif isinstance(data, dict) and data.get("title"):
            st.session_state.mindmap = data
        else:
            st.error("The model did not return a usable mind map. Please try again.")
    if st.session_state.mindmap:
        dot = tree_to_dot(st.session_state.mindmap)
        try:
            st.graphviz_chart(dot, use_container_width=True)
        except TypeError:
            st.graphviz_chart(dot)
        with st.expander("Text outline"):
            st.markdown(tree_to_outline(st.session_state.mindmap))

# ---------------------------- Audio -----------------------------------------
if feature == "audio":
    n_turns = st.slider("Number of turns", 4, 12, 8, key="n_turns")
    if st.button("🧁 Generate podcast", key="btn_audio"):
        prompt = (
            f"{SOURCE_RULES}\n\n"
            f"Write a podcast script of exactly {n_turns} turns between two hosts, Alex and Sam, "
            "discussing the sources. Use short, casual turns. Start with a hello and end with a wrap-up. "
            'Return ONLY a JSON array like [{"speaker": "Alex", "text": "..."}]. '
            'The speaker must be "Alex" or "Sam".\n\n'
            f"SOURCES:\n{SOURCES}"
        )
        st.session_state.audio_script = None
        st.session_state.audio_bytes = None
        st.session_state.audio_error = None
        with st.spinner("Writing the script..."):
            data, err = generate_json(prompt)
        script = []
        if err:
            st.error(err)
        else:
            for it in as_list(data) or []:
                if isinstance(it, dict) and it.get("text"):
                    script.append(
                        {"speaker": str(it.get("speaker", "Alex")), "text": str(it["text"])}
                    )
            if not script:
                st.error("The model did not return a usable script. Please try again.")
        if script:
            st.session_state.audio_script = script
            with st.spinner("Turning the script into audio..."):
                try:
                    st.session_state.audio_bytes = build_audio(script)
                except Exception as e:  # noqa: BLE001
                    st.session_state.audio_error = (
                        "The audio could not be created, but the script is below. (" + str(e)[:150] + ")"
                    )

    if st.session_state.audio_error:
        st.error(st.session_state.audio_error)
    if st.session_state.audio_bytes:
        st.audio(st.session_state.audio_bytes, format="audio/mp3")
        st.download_button(
            "Download audio (.mp3)",
            data=st.session_state.audio_bytes,
            file_name="podcast.mp3",
            mime="audio/mpeg",
            key="dl_audio",
        )
    if st.session_state.audio_script:
        with st.expander("Script"):
            for turn in st.session_state.audio_script:
                st.markdown(f"**{turn['speaker']}:** {turn['text']}")

# ---------------------------- Chat input (must stay last) -------------------
question = st.chat_input("Ask a question about your sources") if feature == "chat" else None
if question:
    st.session_state.chat.append({"role": "user", "content": question})
    history = st.session_state.chat[-7:-1]
    history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
    prompt = (
        f"{SOURCE_RULES}\n\n"
        "Answer the question using ONLY the sources. Cite pages like (file name, page N). "
        "If the answer is not in the sources, say so clearly instead of guessing.\n\n"
        f"CHAT SO FAR:\n{history_text}\n\n"
        f"QUESTION: {question}\n\n"
        f"SOURCES:\n{SOURCES}"
    )
    with st.spinner("Thinking..."):
        answer, err = generate(prompt)
    st.session_state.chat.append({"role": "assistant", "content": answer if answer else err})
    st.rerun()
