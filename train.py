import csv

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from text_utils import clean_text

# 1. Load data and remove duplicate messages
df = pd.read_csv("data/sms.tsv", sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)
print("Raw rows:", len(df))
df = df.drop_duplicates(subset="text")
print("After removing duplicates:", len(df))
print(df["label"].value_counts())

# 2. Train/test split (80:20), same spam ratio in both
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

# 3. Compare two models using 5-fold cross-validation
models = {
    "Naive Bayes": (MultinomialNB(), {"model__alpha": [0.1, 0.5, 1.0]}),
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        {"model__C": [0.1, 1, 10]}),
}
results = {}
for name, (model, grid) in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean_text)), ("model", model)])
    search = GridSearchCV(pipe, grid, cv=5, scoring="f1_macro")
    search.fit(X_train, y_train)
    results[name] = search
    print(f"{name}: CV macro F1 = {search.best_score_:.3f}, best = {search.best_params_}")

# 4. Pick the best model by CV score (test data is not used for choosing)
best_name = max(results, key=lambda n: results[n].best_score_)
best = results[best_name].best_estimator_
pred = best.predict(X_test)
print("\nSelected:", best_name)
print(classification_report(y_test, pred, digits=3))
print("Spam F1:", round(f1_score(y_test, pred, pos_label="spam"), 3))

# 5. Save model, vectorizer and charts
joblib.dump(best.named_steps["model"], "outputs/spam_model.pkl")
joblib.dump(best.named_steps["tfidf"], "outputs/vectorizer.pkl")

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title(f"Confusion matrix - {best_name}")
plt.savefig("outputs/confusion_matrix.png", bbox_inches="tight")
plt.close()

df["label"].value_counts().plot(kind="bar")
plt.title("Spam vs Ham message count")
plt.savefig("outputs/spam_distribution.png", bbox_inches="tight")

# 6. Error analysis: save wrong predictions
errors = pd.DataFrame({"text": X_test, "actual": y_test, "predicted": pred})
errors[errors.actual != errors.predicted].to_csv("outputs/errors.csv", index=False)
