# Spam Message Detection

Classifies SMS messages as spam or ham.

## Data
SMS Spam Collection (UCI), 5,574 messages; 5,171 after removing duplicate texts.

## Method
- Text cleaning (lowercase, remove numbers and punctuation) and TF-IDF
- 80:20 stratified train-test split
- Naive Bayes vs Logistic Regression, tuned with 5-fold GridSearchCV (macro F1)

## Results
| Model | CV macro F1 |
|---|---:|
| Naive Bayes (selected) | 0.953 |
| Logistic Regression | 0.949 |

Test set (1,035 messages): accuracy 0.981, spam precision 0.966, recall 0.878, F1 0.920.
Main weakness: 16 of 131 spam messages were missed.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py
