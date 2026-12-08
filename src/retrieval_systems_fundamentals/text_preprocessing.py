from nltk import word_tokenize
from nltk.corpus import stopwords


def preprocess(text: str) -> list[str]:
    """Return the lowercase alphanumeric tokens from the input text."""
    text_lower = text.lower()
    tokens = word_tokenize(text_lower)
    return [word for word in tokens if word.isalnum()]

def preprocess_without_stopwords(text: str) -> list[str]:
    """Remove Portuguese stopwords while preserving 'e', 'ou', and 'não'."""
    excluded_words = set(stopwords.words("portuguese")) - {"e", "ou", "não"}
    return [token for token in preprocess(text) if token not in excluded_words]

