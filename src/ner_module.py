import spacy
import pandas as pd

from .config import LAPTOPS_SPECS_PARQUET, LAPTOPS_SPECS_NER_PARQUET

# Load spaCy NER model once
nlp_ner = spacy.load("en_core_web_sm")


def extract_brand_or_model(title: str):
    """
    Use spaCy NER to pull out a brand or model-like entity
    from the product_title.
    We take the first ORG or PRODUCT entity if present.
    """
    if not isinstance(title, str) or not title.strip():
        return None
    doc = nlp_ner(title)
    for ent in doc.ents:
        if ent.label_ in ("ORG", "PRODUCT"):
            return ent.text
    return None


def add_ner_fields() -> pd.DataFrame:
    """
    Load laptops_clean_specs.parquet, add a 'brand_or_model' column
    using spaCy NER, and save to laptops_clean_specs_ner.parquet.
    """
    print(f"Loading specs data from {LAPTOPS_SPECS_PARQUET} ...")
    df = pd.read_parquet(LAPTOPS_SPECS_PARQUET)

    print("Running spaCy NER on product_title ...")
    df["brand_or_model"] = df["product_title"].apply(extract_brand_or_model)

    df.to_parquet(LAPTOPS_SPECS_NER_PARQUET)
    print(f"Saved specs + NER to {LAPTOPS_SPECS_NER_PARQUET}")

    return df
