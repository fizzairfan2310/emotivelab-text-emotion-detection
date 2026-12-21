"""Interactive emotion classification demo."""

from html import escape
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "distilbert_emotion"
EMOTIONS = {
    "sadness": ("😢", "#7399EB", "A quiet, low-energy tone"),
    "joy": ("✨", "#E8AD49", "A bright, positive tone"),
    "love": ("💗", "#E984A9", "An affectionate tone"),
    "anger": ("🔥", "#E87865", "A frustrated, intense tone"),
    "fear": ("🌙", "#A18DD8", "An anxious, uncertain tone"),
    "surprise": ("⚡", "#70B8A9", "An unexpected or startled tone"),
}
EXAMPLES = [
    ("Joy", "I finally got the job I was hoping for, and I can't stop smiling."),
    ("Sadness", "I miss my old friends and feel lonely tonight."),
    ("Love", "I adore my partner and feel such affection for them."),
    ("Anger", "I am furious that they ignored my request again."),
    ("Fear", "I feel nervous about what might happen tomorrow."),
    ("Surprise", "I was shocked to see my friends waiting at my house."),
]


@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return tokenizer, model, device


def predict(text):
    tokenizer, model, device = load_model()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**encoded).logits[0], dim=-1).cpu().tolist()
    return sorted(
        [(model.config.id2label[i].lower(), float(score)) for i, score in enumerate(probabilities)],
        key=lambda pair: pair[1], reverse=True,
    )


def use_example(text):
    st.session_state.message = text
    st.session_state.result = None


def clear_result():
    st.session_state.result = None


def result_html(ranked):
    winner, confidence = ranked[0]
    icon, color, description = EMOTIONS[winner]
    bars = []
    for label, score in ranked:
        label_icon, bar_color, _ = EMOTIONS[label]
        value = score * 100
        bars.append(
            '<div class="score-row">'
            f'<div class="score-label"><span>{label_icon}</span>{escape(label.title())}'
            f'<strong>{value:.1f}%</strong></div>'
            f'<div class="score-track" role="progressbar" aria-label="{escape(label)}" '
            f'aria-valuenow="{value:.1f}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="score-fill" style="width:{value:.1f}%;background:{bar_color}"></div>'
            '</div></div>'
        )
    return f"""
    <section class="result-panel emotion-{winner}" aria-live="polite">
      <div class="eyebrow">YOUR TEXT FEELS MOST LIKE</div>
      <div class="result-main">
        <div class="emotion-orb"><span>{icon}</span></div>
        <div><h2>{escape(winner.title())}</h2><p>{escape(description)}</p>
        <div class="confidence"><strong>{confidence * 100:.1f}%</strong> model score</div></div>
      </div>
      <div class="rule"></div>
      <div class="eyebrow">THE FULL EMOTION SPECTRUM</div>
      <div class="scores">{''.join(bars)}</div>
      <p class="fine-print">These scores describe model output. They cannot tell us how someone truly feels. Love and joy, or surprise and anger, can be confused.</p>
    </section>"""


st.set_page_config(page_title="Emotive Lab | Text Emotion Detector", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")
st.html(ROOT / "assets" / "theme.css")
st.session_state.setdefault("message", "")
st.session_state.setdefault("result", None)

st.html("""
<div class="site-nav"><div class="brand-mark">✦</div><div class="brand">EMOTIVE<span>LAB</span></div>
<div class="nav-tag">AN NLP EXPERIMENT</div></div>
<section class="hero">
  <div class="hero-copy"><div class="hero-kicker"><span class="live-dot"></span> LANGUAGE, FELT DIFFERENTLY</div>
  <h1>What emotion lives<br><em>between your words?</em></h1>
  <p>Write a thought. Explore the emotional signal our fine-tuned language model finds in it.</p></div>
  <div class="hero-art" aria-hidden="true"><div class="halo one"></div><div class="halo two"></div>
  <div class="hero-core">✦</div><span class="float-icon i1">✨</span><span class="float-icon i2">💗</span>
  <span class="float-icon i3">🌙</span><span class="float-icon i4">⚡</span></div>
</section>""")

left, right = st.columns([1.08, 0.92], gap="large")
with left:
    st.html('<div class="section-kicker">01 / THE EXPERIENCE</div><h2 class="section-title">Start with a sentence.</h2><p class="section-subtitle">Choose an example or write your own. English text works best.</p>')
    sample_columns = st.columns(3, gap="small")
    for index, (name, sample) in enumerate(EXAMPLES):
        with sample_columns[index % 3]:
            st.button(f"{EMOTIONS[name.lower()][0]}  {name}", key=f"sample_{name.lower()}",
                      on_click=use_example, args=(sample,), use_container_width=True)
    st.text_area("Your words", key="message",
                 placeholder="I finally heard the good news, and I can't stop smiling...",
                 height=175, max_chars=1000, on_change=clear_result)
    action, hint = st.columns([0.45, 0.55], vertical_alignment="center")
    with action:
        submitted = st.button("Reveal emotion  ↗", type="primary", use_container_width=True)
    with hint:
        st.caption("One sentence or a short paragraph works best.")
    if submitted:
        message = st.session_state.message.strip()
        if not message:
            st.warning("Write a sentence or choose an example first.")
        elif not MODEL_DIR.exists():
            st.error("The trained model is missing. Run notebook 03 first.")
        else:
            with st.spinner("Reading the emotional signal..."):
                st.session_state.result = predict(message)

with right:
    st.html('<div class="section-kicker">02 / THE READING</div><h2 class="section-title">Your emotional spectrum.</h2><p class="section-subtitle">One leading emotion, with the full picture beside it.</p>')
    if st.session_state.result:
        st.html(result_html(st.session_state.result))
    else:
        st.html('''<section class="empty-panel"><div class="empty-orb">✦</div>
        <h3>There is a story in every sentence.</h3>
        <p>Your emotion reading will appear here after you submit your text.</p>
        <div class="empty-emotions">😢 &nbsp; ✨ &nbsp; 💗 &nbsp; 🔥 &nbsp; 🌙 &nbsp; ⚡</div></section>''')

st.html('''<section class="project-strip"><div><span>THE PROJECT</span>
<h3>Pretrained language understanding, adapted to emotion.</h3></div>
<p>We fine-tuned DistilBERT with a new six-class classification head, compared it with a TF-IDF baseline, and evaluated both on held-out test data.</p></section>''')
st.caption("Academic demonstration · Trained on short English text · Not a mental health assessment")
