import streamlit as st
import pickle

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# Page title
st.title("📰 Fake News Detection System")

st.write("Paste any news article below to check whether it is Fake or Real.")

# Input text
news = st.text_area("Enter News Article")

# Predict button
if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news text.")
    
    else:
        # Convert text to vector
        vector = vectorizer.transform([news])

        # Predict
        prediction = model.predict(vector)

        if prediction[0] == 1:
            st.success("✅ This News is REAL")
        else:
            st.error("❌ This News is FAKE")