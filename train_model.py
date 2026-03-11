# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import re
import string
import nltk
import pickle

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =========================
# DOWNLOAD STOPWORDS
# =========================

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


# =========================
# LOAD DATASET
# =========================

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")


# =========================
# ADD LABELS
# =========================

fake["label"] = 0
true["label"] = 1


# =========================
# MERGE DATASET
# =========================

data = pd.concat([fake, true])
data = data.sample(frac=1)


# =========================
# TEXT CLEANING FUNCTION
# =========================

def clean_text(text):

    # lowercase
    text = text.lower()

    # remove URLs
    text = re.sub(r'http\S+', '', text)

    # remove numbers
    text = re.sub(r'\d+', '', text)

    # remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    text = " ".join(words)

    return text


# =========================
# APPLY CLEANING
# =========================

data["text"] = data["text"].apply(clean_text)


# =========================
# DEFINE INPUT AND OUTPUT
# =========================

X = data["text"]
y = data["label"]


# =========================
# TF-IDF VECTORIZATION
# =========================

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# TRAIN MODEL
# =========================

model = LogisticRegression()

model.fit(X_train, y_train)


# =========================
# TEST MODEL
# =========================

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))


# =========================
# SAVE MODEL
# =========================

pickle.dump(model, open("model/model.pkl","wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl","wb"))