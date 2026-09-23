import matplotlib.pyplot as plt
import pandas as pd

# Cleaned data load panny
df = pd.read_csv("data/cleaned_spam_data.csv")

# Plot spam vs ham count
counts = df['label'].value_counts()

plt.figure(figsize=(6, 4))
counts.plot(kind='bar', color=['blue', 'red'])
plt.title('Spam vs Ham Message Count')
plt.xlabel('Category')
plt.ylabel('Count')
plt.xticks(rotation=0)

# Save chart to outputs folder
plt.savefig('outputs/spam_distribution.png')
print(
    'Task 4 Completed: Visualization saved to outputs/spam_distribution.png'
)