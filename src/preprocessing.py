import re
import pandas as pd
import numpy as np
import spacy

from .config import (
    RAW_TSV,
    DATA_INTERMEDIATE,
    LAPTOPS_PARQUET,
    LAPTOPS_CLEAN_PARQUET,
    LAPTOPS_SPECS_PARQUET,
)

PUNCT_RE = re.compile(r"[^\w\s]")
LAPTOP_REGEX = re.compile(r"\b(laptop|notebook|chromebook)\b", re.IGNORECASE)


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_laptop_title(title: str) -> bool:
    if not isinstance(title, str):
        return False
    return bool(LAPTOP_REGEX.search(title))


def load_raw_electronics() -> pd.DataFrame:
    print(f"Loading raw TSV from {RAW_TSV} ...")
    df = pd.read_csv(RAW_TSV, sep="\t", dtype=str)
    for col in ["helpful_votes", "total_votes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def filter_helpful_verified(df: pd.DataFrame) -> pd.DataFrame:
    print("Filtering to verified + helpful reviews ...")
    df = df.copy()
    if "verified_purchase" in df.columns:
        df = df[df["verified_purchase"] == "Y"]
    df["helpful_votes"] = df["helpful_votes"].fillna(0).astype(int)
    df["total_votes"] = df["total_votes"].fillna(0).astype(int)
    has_votes = df["total_votes"] > 0
    helpful_ratio = df["helpful_votes"] / df["total_votes"].replace(0, np.nan)
    df = df[
        ((df["helpful_votes"] >= 1) & has_votes & (helpful_ratio >= 0.6))
        | (~has_votes)
    ].copy()
    print(f"Remaining reviews after filter: {len(df)}")
    return df


def filter_laptops(df: pd.DataFrame) -> pd.DataFrame:
    print("Filtering to laptop-related reviews ...")
    mask = df["product_title"].apply(is_laptop_title)
    df_laptops = df[mask].copy()
    print(f"Laptop reviews: {len(df_laptops)}")
    return df_laptops


def add_normalized_text(df: pd.DataFrame) -> pd.DataFrame:
    print("Normalizing text ...")
    df = df.copy()

    # Handle different possible column names
    if "review_title" in df.columns:
        title_col = "review_title"
    elif "review_headline" in df.columns:
        title_col = "review_headline"
    else:
        # fallback: no title column, just use empty string
        title_col = None

    # review body column name (most Amazon datasets use 'review_body')
    if "review_body" in df.columns:
        body_col = "review_body"
    else:
        # if something weird, just use empty string
        body_col = None

    # Fill missing
    if title_col is not None:
        df[title_col] = df[title_col].fillna("")
    else:
        df["__tmp_title"] = ""
        title_col = "__tmp_title"

    if body_col is not None:
        df[body_col] = df[body_col].fillna("")
    else:
        df["__tmp_body"] = ""
        body_col = "__tmp_body"

    # Combine into a single raw text field
    df["text_raw"] = (df[title_col] + ". " + df[body_col]).str.strip()

    # Normalize (lowercase, remove punctuation, collapse spaces)
    df["text_norm"] = df["text_raw"].apply(normalize_text)
    return df



def build_spacy_pipelines():
    print("Loading spaCy pipelines ...")
    # Load the full small English model with its default pipeline
    # (tok2vec, tagger, parser, senter, attribute_ruler, lemmatizer, ner)
    nlp = spacy.load("en_core_web_sm")
    # We can just reuse the same pipeline for sentence splitting
    nlp_sents = nlp
    return nlp, nlp_sents



def lemmatize_and_split(df: pd.DataFrame, batch_size: int = 256) -> pd.DataFrame:
    print("Lemmatizing and splitting into sentences ...")
    nlp, nlp_sents = build_spacy_pipelines()
    texts = df["text_raw"].tolist()
    lemmas = []
    sents_list = []

    for doc in nlp.pipe(texts, batch_size=batch_size):
        tokens = [
            tok.lemma_.lower()
            for tok in doc
            if not tok.is_stop and not tok.is_punct and tok.lemma_.strip()
        ]
        lemmas.append(" ".join(tokens))

    for doc in nlp_sents.pipe(texts, batch_size=batch_size):
        sents = [s.text.strip() for s in doc.sents if len(s.text.strip()) > 10]
        sents_list.append(sents)

    df = df.copy()
    df["text_lemma"] = lemmas
    df["sents"] = sents_list
    return df


def extract_ram_gb(title: str):
    if not isinstance(title, str):
        return None
    m = re.search(r"(\d+)\s*GB", title, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def extract_screen_inches(title: str):
    if not isinstance(title, str):
        return None
    m = re.search(r"(\d{2}\.?\d*)\s*(?:\"|-?inch|in)", title, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def extract_storage_type(title: str):
    if not isinstance(title, str):
        return None
    t = title.lower()
    if "ssd" in t:
        return "SSD"
    if "hdd" in t or "hard drive" in t:
        return "HDD"
    if "emmc" in t:
        return "eMMC"
    return None


def add_specs(df: pd.DataFrame) -> pd.DataFrame:
    print("Extracting specs from product_title ...")
    df = df.copy()
    df["ram_gb"] = df["product_title"].apply(extract_ram_gb)
    df["screen_inches"] = df["product_title"].apply(extract_screen_inches)
    df["storage_type"] = df["product_title"].apply(extract_storage_type)
    return df


def run_full_preprocessing():
    DATA_INTERMEDIATE.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_electronics()
    df = filter_helpful_verified(df_raw)
    df = filter_laptops(df)
    df = add_normalized_text(df)
    df.to_parquet(LAPTOPS_PARQUET)

    df = lemmatize_and_split(df)
    df = add_specs(df)

    df.to_parquet(LAPTOPS_CLEAN_PARQUET)
    df.to_parquet(LAPTOPS_SPECS_PARQUET)
    print(f"Saved cleaned data to {LAPTOPS_CLEAN_PARQUET}")
