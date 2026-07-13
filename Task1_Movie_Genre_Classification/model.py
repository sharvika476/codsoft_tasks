import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------
# Load Data
# -------------------------

train_df = pd.read_csv(
    "dataset/train_data.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    engine="python"
)

test_df = pd.read_csv(
    "dataset/test_data.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "DESCRIPTION"],
    engine="python"
)

test_solution = pd.read_csv(
    "dataset/test_data_solution.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    engine="python"
)

print("Training Data:", train_df.shape)
print("Testing Data:", test_df.shape)

# -------------------------
# Text Cleaning
# -------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

train_df["DESCRIPTION"] = train_df["DESCRIPTION"].apply(clean_text)
test_df["DESCRIPTION"] = test_df["DESCRIPTION"].apply(clean_text)

# -------------------------
# TF-IDF
# -------------------------

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

X_train = vectorizer.fit_transform(train_df["DESCRIPTION"])
X_test = vectorizer.transform(test_df["DESCRIPTION"])

y_train = train_df["GENRE"]
y_test = test_solution["GENRE"]

# -------------------------
# Logistic Regression
# -------------------------

model = LogisticRegression(max_iter=1000)

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# -------------------------
# Prediction
# -------------------------

predictions = model.predict(X_test)

# -------------------------
# Evaluation
# -------------------------

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")

print(classification_report(y_test, predictions, zero_division=0))