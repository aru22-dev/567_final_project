# src/aspects.py

import re
import pandas as pd

from .config import ASPECT_SENTENCES_PARQUET
from .preprocessing import (
    load_raw_electronics,
    filter_helpful_verified,
    filter_laptops,
)

# Simple aspect lexicon – you can mention this in your report
ASPECT_LEXICON = {
    "battery": ["battery", "charge", "charging", "life", "power"],
    "display": ["screen", "display", "panel", "resolution", "brightness", "glare"],
    "performance": ["performance", "speed", "slow", "lag", "snappy", "processor", "cpu", "ram"],
    "portability": ["weight", "lightweight", "portable", "thin", "carry"],
    "build_quality": ["build", "quality", "chassis", "hinge", "keyboard", "trackpad", "touchpad"],
    "price_value": ["price", "value", "worth", "expensive", "cheap", "deal"],
}


def get_sentence_aspects(sentence: str) -> list[str]:
    """Return all aspects mentioned in a sentence using the lexicon."""
    if not isinstance(sentence, str):
        return []
    text = sentence.lower()
    matched = []
    for asp, keywords in ASPECT_LEXICON.items():
        if any(re.search(rf"\b{kw}\b", text) for kw in keywords):
            matched.append(asp)
    return matched


def split_text_to_sentences(text: str) -> list[str]:
    """
    Very simple sentence splitter using punctuation.
    We do NOT rely on any precomputed 'sents' column here.
    """
    if not isinstance(text, str):
        return []
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    sents = [p.strip() for p in parts if len(p.strip()) > 10]
    return sents


def build_aspect_sentence_df() -> pd.DataFrame:
    """
    Build aspect-level sentences directly from the RAW TSV:
    1. Load raw electronics reviews.
    2. Filter to verified + helpful.
    3. Filter to laptop-related products.
    4. Build sentences from review_headline + review_body.
    5. Tag aspects with a lexicon.
    6. If nothing matches, fall back to 'general' for all sentences.
    """
    print("Loading raw data again for aspect extraction ...")
    df_raw = load_raw_electronics()
    df = filter_helpful_verified(df_raw)
    df = filter_laptops(df)

    records = []

    # ---------- First pass: lexicon-based aspects ----------
    for idx, row in df.iterrows():
        product = row.get("product_title", "")
        rating = row.get("star_rating", None)

        # These columns definitely exist in the raw TSV
        title = row.get("review_title") or row.get("review_headline") or ""
        body = row.get("review_body") or ""
        full_text = (str(title) + ". " + str(body)).strip()

        sents = split_text_to_sentences(full_text)
        for s in sents:
            aspects = get_sentence_aspects(s)
            if aspects:
                records.append(
                    {
                        "review_idx": idx,
                        "product_title": product,
                        "star_rating": rating,
                        "sentence": s,
                        "aspects": aspects,
                    }
                )

    # ---------- Fallback: no lexicon matches at all ----------
    if not records:
        print(
            "No aspect matches found with lexicon – "
            "falling back to 'general' aspect for all sentences."
        )
        for idx, row in df.iterrows():
            product = row.get("product_title", "")
            rating = row.get("star_rating", None)
            title = row.get("review_title") or row.get("review_headline") or ""
            body = row.get("review_body") or ""
            full_text = (str(title) + ". " + str(body)).strip()
            sents = split_text_to_sentences(full_text)
            for s in sents:
                records.append(
                    {
                        "review_idx": idx,
                        "product_title": product,
                        "star_rating": rating,
                        "sentence": s,
                        "aspects": ["general"],
                    }
                )

    sent_df = pd.DataFrame(records)
    print(f"Extracted {len(sent_df)} aspect sentences.")
    sent_df.to_parquet(ASPECT_SENTENCES_PARQUET)
    print(f"Saved aspect sentences to {ASPECT_SENTENCES_PARQUET}")
    return sent_df
