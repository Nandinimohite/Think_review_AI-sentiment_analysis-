from textblob import TextBlob


def classify_review(review: str) -> str:
    """Classify a review as Positive, Negative, or Neutral."""
    score = TextBlob(str(review)).sentiment.polarity
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"
