import os
import re
import string
import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw_spam_data.csv")


# Function to clean text
def clean_text(text):
  text = text.lower()  # Convert to lowercase
  text = re.sub(r'\d+', '', text)  # Remove numbers
  text = text.translate(
      str.maketrans('', '', string.punctuation)
  )  # Remove punctuation
  return text.strip()


# Clean text column
df['clean_text'] = df['text'].apply(clean_text)

# Drop any missing cleaned values
df.dropna(subset=['clean_text'], inplace=True)

# Save processed data
df.to_csv("data/cleaned_spam_data.csv", index=False)
print("Task 2 Completed: Cleaned data saved to data/cleaned_spam_data.csv")