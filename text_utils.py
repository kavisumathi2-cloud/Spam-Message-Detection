import re
import string


def clean_text(text):
    """Lowercase, then remove numbers and punctuation."""
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    return text.translate(str.maketrans("", "", string.punctuation))
