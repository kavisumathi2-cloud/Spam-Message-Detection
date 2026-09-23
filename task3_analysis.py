import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Cleaned data load panny
df = pd.read_csv("data/cleaned_spam_data.csv")

# Text vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Save outputs
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/spam_model.pkl")
joblib.dump(vectorizer, "outputs/vectorizer.pkl")
print("Task 3 Completed: Model trained and saved to outputs/ folder")