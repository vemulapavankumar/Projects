import pandas as pd
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# --------------------------------
# 1. LOAD DATASET
# --------------------------------

print("Loading dataset...")

df = pd.read_csv(
    "data/twitterdata.csv",
    encoding="latin-1",
    header=None
)

# Select only sentiment and tweet text
df = df[[0, 5]]

# Rename columns
df.columns = ["label", "text"]

# Convert sentiment 4 → 1
df["label"] = df["label"].replace(4, 1)

print("Dataset loaded successfully!")
print("Total samples:", len(df))


# --------------------------------
# 2. TEXT CLEANING
# --------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"@\w+", "", text)        # remove mentions
    text = re.sub(r"#\w+", "", text)        # remove hashtags
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\d+", "", text)         # remove numbers
    return text


print("Cleaning text...")
df["text"] = df["text"].apply(clean_text)


# --------------------------------
# 3. TRAIN TEST SPLIT
# --------------------------------

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Data split complete!")


# --------------------------------
# 4. TF-IDF VECTORIZATION
# --------------------------------

print("Vectorizing text...")

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# --------------------------------
# 5. MODEL TRAINING
# --------------------------------

print("Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

print("Model training completed!")


# --------------------------------
# 6. EVALUATION
# --------------------------------

y_pred = model.predict(X_test_vec)

print("\n==============================")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
print("==============================\n")


# --------------------------------
# 7. SAVE MODEL
# --------------------------------

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully!")