import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Text preprocessing
# -------------------------------
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|bit\.ly\S+', ' URL ', text)
    text = re.sub(r'\d+', ' NUM ', text)
    return text

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv("Dataset_10191.csv")

df.columns = [c.upper() for c in df.columns]
df = df[["LABEL", "TEXT"]]

df["LABEL"] = df["LABEL"].str.lower()
df["LABEL"] = df["LABEL"].replace("smishing", "spam")

df["TEXT"] = df["TEXT"].apply(preprocess)

# -------------------------------
# Train / Test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["TEXT"],
    df["LABEL"],
    test_size=0.2,
    random_state=42,
    stratify=df["LABEL"]
)

# ======================================================
# 🔹 ALGO-1 : SVM (Strong text classifier)
# ======================================================
svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3
    )),
    ("clf", LinearSVC(
        C=1.5,
        class_weight={"spam": 2, "ham": 1},
        random_state=42
    ))
])

svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
print("Algo-1 (SVM) Accuracy:", accuracy_score(y_test, svm_pred))

joblib.dump(svm_model, "algo1_svm.pkl")

# ======================================================
# 🔹 ALGO-2 : Random Forest (different approach)
# ======================================================
rf_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5
    )),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        class_weight={"spam": 2, "ham": 1},
        random_state=42,
        n_jobs=-1
    ))
])

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("Algo-2 (RF) Accuracy:", accuracy_score(y_test, rf_pred))

joblib.dump(rf_model, "algo2_rf.pkl")

print("✅ Both models trained and saved")
