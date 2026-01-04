import numpy as np
import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# -------------------------------
# Text preprocessing
# -------------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|bit\.ly\S+', ' URL ', text)
    text = re.sub(r'\d+', ' NUM ', text)
    return text

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv('spam.tsv', sep="\t")

# Apply preprocessing in code (DO NOT touch dataset)
df['message'] = df['message'].apply(preprocess)

# -------------------------------
# Balance dataset
# -------------------------------
hamDf = df[df['label'] == "ham"]
spamDf = df[df['label'] == "spam"]

hamDf = hamDf.sample(spamDf.shape[0], random_state=42).reset_index(drop=True)
spamDf = spamDf.reset_index(drop=True)

finalDf = pd.concat([hamDf, spamDf], ignore_index=True)

# -------------------------------
# Train / Test split
# -------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    finalDf['message'],
    finalDf['label'],
    test_size=0.2,
    random_state=0,
    stratify=finalDf['label']
)

# -------------------------------
# Model pipeline (BEST PRACTICE)
# -------------------------------
model = Pipeline([
    ('tfidf', TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(3,5),
        min_df=2,
        max_df=0.9
    )),
    ('clf', LinearSVC(
        C=1.5,
        class_weight={'spam': 2, 'ham': 1},
        random_state=42
    ))
])

# -------------------------------
# Train model
# -------------------------------
model.fit(X_train, Y_train)

# -------------------------------
# Evaluation
# -------------------------------
Y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(Y_test, Y_pred))
#print("\nClassification Report:\n", classification_report(Y_test, Y_pred))
#print("\nConfusion Matrix:\n", confusion_matrix(Y_test, Y_pred))

# -------------------------------
# Test custom messages
# -------------------------------
#test_messages = ["Hey, are we still meeting at 5 today?","Your OTP is 728394. Do not share it with anyone.","Someone reported your profile ⚠️ Appeal immediately or account will be disabled. Submit appeal here: bit.ly/appeal-now"]

#test_messages = [preprocess(msg) for msg in test_messages]

#print("\nPredictions for test messages:")
#print(model.predict(test_messages))

# -------------------------------
# Save model (optional)
# -------------------------------
joblib.dump(model, "mySVCModel1.pkl")
