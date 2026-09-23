import os
import pandas as pd

# Create data directory if not exists
os.makedirs("data", exist_ok=True)

# Sample Dataset
raw_data = {
    'post_id': [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    'text': [
        "Congratulations! You won $1000 cash. Claim now!",
        "Hey, are we still meeting today at 5 PM?",
        "URGENT! Your bank account needs verification.",
        "Please submit your project assignment by tonight.",
        "Free entry to win a brand new car! Reply YES.",
        "Can you share the notes for yesterday's class?",
        "WINNER! You have been selected for a free trip.",
        "Call me once you reach home.",
        "Get cheap loans instantly with 0% interest!",
        "Let's catch up over coffee this weekend.",
    ],
    'label': [
        'spam',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham',
    ],
}

df = pd.DataFrame(raw_data)
df.to_csv("data/raw_spam_data.csv", index=False)
print("Task 1 Completed: Raw data saved to data/raw_spam_data.csv")