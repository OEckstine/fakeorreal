import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from transformers import pipeline

MODEL = "Smogy/SMOGY-Ai-images-detector"
POOL = Path("data/game_pool")
WORDS = {"real": "a real photo", "fake": "AI-generated"}

st.set_page_config(page_title="Synthetic or Real?", layout="centered")



@st.cache_resource
def load_model():
    return pipeline("image-classification", model=MODEL)


def predict(image):
    """Return the model's probability that an image is AI-generated."""
    results = load_model()(image.convert("RGB"))
    scores = {r["label"]: r["score"] for r in results}
    return scores.get("artificial", 0.0)


@st.cache_data
def predict_file(path):
    return predict(Image.open(path))



@st.cache_data
def load_pool():
    return pd.read_csv(POOL / "labels.csv")


def display_version(image, size=320):
    """Upscale tiny images (CIFAKE is 32x32) so they're visible."""
    if image.width < size:
        scale = size / image.width
        image = image.resize((size, int(image.height * scale)), Image.NEAREST)
    return image



def new_game():
    order = list(load_pool().index)
    random.shuffle(order)
    st.session_state.order = order
    st.session_state.pos = 0
    st.session_state.guess = None
    st.session_state.score = {"you": 0, "model": 0}


def make_guess(label):
    s = st.session_state
    row = load_pool().loc[s.order[s.pos]]
    ai_prob = predict_file(str(POOL / row.filename))
    s.model_label = "fake" if ai_prob >= 0.5 else "real"
    s.ai_prob = ai_prob
    s.guess = label
    if label == row.label:
        s.score["you"] += 1
    if s.model_label == row.label:
        s.score["model"] += 1


def next_image():
    st.session_state.pos += 1
    st.session_state.guess = None


if "order" not in st.session_state:
    new_game()


st.title("Synthetic or Real?")
st.caption("Can you, or an AI detector, tell a photograph from a generated image?")

tab_game, tab_analyze, tab_about = st.tabs(["Guess First", "Analyze an Image", "About"])

with tab_game:
    s = st.session_state
    pool = load_pool()
    total = len(s.order)

    if s.pos >= total:
        st.subheader("Final score")
        c1, c2 = st.columns(2)
        c1.metric("You", f"{s.score['you']} / {total}")
        c2.metric("Model", f"{s.score['model']} / {total}")
        st.button("Play again", on_click=new_game)
    else:
        row = pool.loc[s.order[s.pos]]

        c1, c2, c3 = st.columns(3)
        c1.metric("Image", f"{s.pos + 1} / {total}")
        c2.metric("You", s.score["you"])
        c3.metric("Model", s.score["model"])

        st.image(display_version(Image.open(POOL / row.filename)))

        if s.guess is None:
            st.write("Is this a real photo or AI-generated?")
            b1, b2 = st.columns(2)
            b1.button("Real photo", on_click=make_guess, args=("real",))
            b2.button("AI-generated", on_click=make_guess, args=("fake",))
        else:
            if s.guess == row.label:
                st.success(f"Correct. This image is {WORDS[row.label]}.")
            else:
                st.error(f"Wrong. This image is {WORDS[row.label]}.")

            confidence = s.ai_prob if s.model_label == "fake" else 1 - s.ai_prob
            model_right = "right" if s.model_label == row.label else "wrong"
            st.write(
                f"The model said **{WORDS[s.model_label]}** "
                f"({confidence:.0%} confident) and was **{model_right}**."
            )
            st.caption(f"Source: {row.source}")
            st.button("Next image", on_click=next_image)

with tab_analyze:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        image = Image.open(uploaded)
        st.image(display_version(image))
        with st.spinner("Analyzing..."):
            ai_prob = predict(image)
        verdict = "AI-generated" if ai_prob >= 0.5 else "Real photo"
        st.metric("Model's verdict", verdict)
        st.progress(ai_prob, text=f"{ai_prob:.0%} likely AI-generated")
        st.caption("Detectors make mistakes. Treat this as one piece of evidence, not proof.")

with tab_about:
    st.subheader("The model")
    st.write(
        f"`{MODEL}` is an image classifier from Hugging Face, fine-tuned on "
        "real and AI-generated images to label inputs as 'artificial' or 'human'."
    )
    st.subheader("How it did on CIFAKE")
    results_path = Path("results.json")
    if results_path.exists():
        r = json.loads(results_path.read_text())
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall", f"{r['overall_accuracy']:.0%}")
        c2.metric("On fakes", f"{r['accuracy_on_fake']:.0%}")
        c3.metric("On real", f"{r['accuracy_on_real']:.0%}")
        st.write(
            "On 500 CIFAKE test images, the model labeled nearly everything as AI-generated. "
            "CIFAKE images are 32x32 pixels, and upscaled low-resolution photos appear to "
            "look 'synthetic' to the detector."
        )
    st.subheader("How it did on modern images")
    pool_path = Path("pool_results.csv")
    if pool_path.exists():
        p = pd.read_csv(pool_path)

        def rate(source, label):
            return p[(p["source"] == source) & (p["label"] == label)]["correct"].iloc[0]

        c1, c2 = st.columns(2)
        c1.metric("Modern fakes caught", f"{rate('Modern', 'fake'):.0%}")
        c2.metric("Modern real correct", f"{rate('Modern', 'real'):.0%}")
        st.write(
            "On recent, high-resolution images the bias flips: the model calls most things real "
            "and misses most AI-generated images. It seems to judge image quality more than "
            "origin, so it fails on the images people would most want it to catch. "
            "(Small sample: 10 images per group.)"
        )