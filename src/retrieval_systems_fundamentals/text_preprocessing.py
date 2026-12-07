from nltk import word_tokenize


def preprocess(text: str) -> list[str]:
    """Return the lowercase alphanumeric tokens from the input text."""
    text_lower = text.lower()
    tokens = word_tokenize(text_lower)
    return [word for word in tokens if word.isalnum()]
