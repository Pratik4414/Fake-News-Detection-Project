from pathlib import Path
import pickle

import streamlit as st

from text_utils import clean_text, get_english_stopwords

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


@st.cache_resource
def load_artifacts():
    with open(MODEL_DIR / "model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open(MODEL_DIR / "vectorizer.pkl", "rb") as vec_file:
        vectorizer = pickle.load(vec_file)
    stop_words = get_english_stopwords()
    return model, vectorizer, stop_words


st.set_page_config(page_title="Fake News Detection System", page_icon="📰")
st.title("📰 Fake News Detection System")
st.write("Paste a news article below to classify it as Fake or Real using TF-IDF + Logistic Regression.")

model, vectorizer, stop_words = load_artifacts()
news = st.text_area("Enter News Article", height=220)

if st.button("Predict"):
    if not news.strip():
        st.warning("Please enter some news text.")
    else:
        cleaned = clean_text(news, stop_words)
        if not cleaned:
            st.warning("Input contained no usable words after text preprocessing.")
        else:
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]

            confidence_text = ""
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vector)[0]
                confidence_text = f" (confidence: {proba[int(prediction)] * 100:.1f}%)"

            if prediction == 1:
                st.success(f"This article is classified as **REAL**{confidence_text}.")
            else:
                st.error(f"This article is classified as **FAKE**{confidence_text}.")

            st.caption(
                "Note: This model is trained on the historical ISOT dataset and reflects linguistic patterns "
                "from that dataset rather than live fact-checking."
            )
