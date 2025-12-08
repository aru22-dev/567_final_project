import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    DATA_GOLD,
    ASPECT_SENTIMENT_PARQUET,
    LAPTOPS_SPECS_NER_PARQUET,
    SENTIMENT_GOLD_CSV,
    SUMMARIZATION_GOLD_CSV,
    NER_GOLD_CSV,
)


def make_sentiment_gold(n_samples: int = 40):
    """Sample some aspect sentences to hand-label sentiment."""
    print("Preparing sentiment_gold.csv template ...")
    sent_df = pd.read_parquet(ASPECT_SENTIMENT_PARQUET)

    # Just sample some sentences for manual labeling
    sampled = sent_df.sample(min(n_samples, len(sent_df)), random_state=42)
    out = sampled[["sentence"]].drop_duplicates().copy()
    out["gold_sentiment"] = ""  # you will fill: positive/negative/neutral

    out.to_csv(SENTIMENT_GOLD_CSV, index=False)
    print(f"  -> Wrote {len(out)} rows to {SENTIMENT_GOLD_CSV}")


def make_summarization_gold():
    """Create a template using the existing aspect summaries."""
    print("Preparing summarization_gold.csv template ...")
    from src.config import ASPECT_SUMMARIES_CSV

    summaries = pd.read_csv(ASPECT_SUMMARIES_CSV)

    # We’ll use textrank_summary as the system summary for evaluation
    out = summaries[["aspect", "textrank_summary"]].copy()
    out = out.rename(columns={"textrank_summary": "system_summary"})
    out["reference_summary"] = ""  # you will write short human-written summaries

    out.to_csv(SUMMARIZATION_GOLD_CSV, index=False)
    print(f"  -> Wrote {len(out)} rows to {SUMMARIZATION_GOLD_CSV}")


def make_ner_gold(n_samples: int = 40):
    """Sample some products to hand-label brand/model."""
    print("Preparing ner_gold.csv template ...")
    df = pd.read_parquet(LAPTOPS_SPECS_NER_PARQUET)

    sampled = df[["product_title"]].drop_duplicates().sample(
        min(n_samples, len(df)), random_state=42
    )
    sampled["gold_brand_or_model"] = ""  # you will fill this manually

    sampled.to_csv(NER_GOLD_CSV, index=False)
    print(f"  -> Wrote {len(sampled)} rows to {NER_GOLD_CSV}")


if __name__ == "__main__":
    DATA_GOLD.mkdir(parents=True, exist_ok=True)
    make_sentiment_gold()
    make_summarization_gold()
    make_ner_gold()
    print("All gold templates prepared.")
