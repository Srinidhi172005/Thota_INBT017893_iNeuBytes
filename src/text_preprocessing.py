import re
import string


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "this", "those", "these", "i", "you", "we", "they",
    "but", "or", "if", "so", "very", "can", "just", "about", "into", "than",
}


def clean_text(text: str) -> str:
    """Normalize text for sentiment classification."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [token for token in text.split() if token not in STOPWORDS]
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()
