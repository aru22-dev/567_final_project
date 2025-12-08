# src/sentiment.py

import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

from .config import ASPECT_SENTENCES_PARQUET, ASPECT_SENTIMENT_PARQUET

# Make sure the VADER lexicon is available
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()


def sentiment_label(sentence: str, pos_thresh: float = 0.2, neg_thresh: float = -0.2) -> str:
    """
    Map a sentence to 'positive', 'negative', or 'neutral'
    using the VADER compound score.
    """
    if not isinstance(sentence, str) or not sentence.strip():
        return "neutral"
    score = sia.polarity_scores(sentence)["compound"]
    if score > pos_thresh:
        return "positive"
    elif score < neg_thresh:
        return "negative"
    else:
        return "neutral"


def add_sentiment_to_aspects() -> pd.DataFrame:
    """
    Load aspect_sentences.parquet, add a 'sentiment' column,
    and save to aspect_sentences_sentiment.parquet.
    """
    print(f"Loading aspect sentences from {ASPECT_SENTENCES_PARQUET} ...")
    sent_df = pd.read_parquet(ASPECT_SENTENCES_PARQUET)

    print("Assigning sentiment labels with VADER ...")
    sent_df["sentiment"] = sent_df["sentence"].apply(sentiment_label)

    sent_df.to_parquet(ASPECT_SENTIMENT_PARQUET)
    print(f"Saved aspect + sentiment to {ASPECT_SENTIMENT_PARQUET}")

    return sent_df
