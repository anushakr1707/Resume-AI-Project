# train.py
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils import clean_text

# 1. Load data
df = pd.read_csv("data/resume_dataset.csv")
print("Dataset loaded:", df.shape)
print("Columns:", df.columns.tolist())

# 2. Rename columns to match our code
df = df.rename(columns={"Resume": "resume_text", "Category": "job_role"})

# 3. Drop empty rows
df = df.dropna(subset=["resume_text", "job_role"])
print("After cleaning:", df.shape)
print("Job roles found:", df["job_role"].unique())

# 4. Clean text
df["clean_text"] = df["resume_text"].apply(clean_text)

# 5. TF-IDF
tfidf = TfidfVectorizer(max_features=1500)
X = tfidf.fit_transform(df["clean_text"])
y = df["job_role"]

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# 9. Save
with open("models/trained_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("\nModel saved successfully!")