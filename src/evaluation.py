import pandas as pd
from sklearn.metrics import classification_report
from rouge_score import rouge_scorer

from .config import (
    ASPECT_SENTIMENT_PARQUET,
    ASPECT_SUMMARIES_CSV,
    LAPTOPS_SPECS_NER_PARQUET,
    SENTIMENT_GOLD_CSV,
    SUMMARIZATION_GOLD_CSV,
    NER_GOLD_CSV,
)


import pandas as pd
from sklearn.metrics import classification_report

from .config import (
    ASPECT_SENTIMENT_PARQUET,
    SENTIMENT_GOLD_CSV,
    SUMMARIZATION_GOLD_CSV,
    NER_GOLD_CSV,
    ASPECT_SUMMARIES_CSV,
    LAPTOPS_SPECS_NER_PARQUET,
)

VALID_LABELS = {"positive", "negative", "neutral"}


def eval_sentiment():
    sent_df = pd.read_parquet(ASPECT_SENTIMENT_PARQUET)
    gold = pd.read_csv(SENTIMENT_GOLD_CSV)

    # --- Normalize both gold + predicted labels to clean strings ---
    gold["gold_sentiment"] = (
        gold["gold_sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # In case your sentiment column has floats / NaN, coerce to string
    sent_df["sentiment"] = (
        sent_df["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    merged = pd.merge(
        gold,
        sent_df[["sentence", "sentiment"]].drop_duplicates("sentence"),
        on="sentence",
        how="left",
    )

    # Drop missing / empty and keep only valid class labels
    merged = merged.dropna(subset=["gold_sentiment", "sentiment"])
    merged = merged[
        merged["gold_sentiment"].isin(VALID_LABELS)
        & merged["sentiment"].isin(VALID_LABELS)
    ]

    if merged.empty:
        print("Sentiment evaluation: no usable labeled pairs after filtering.")
        return

    print("Sentiment evaluation:")
    print(
        classification_report(
            merged["gold_sentiment"],
            merged["sentiment"],
            labels=["positive", "negative", "neutral"],
        )
    )



def eval_summarization():
    # We assume summarization_gold.csv already has:
    # aspect, system_summary, reference_summary
    df = pd.read_csv(SUMMARIZATION_GOLD_CSV)

    # Coerce to clean strings and handle NaN
    df["reference_summary"] = (
        df["reference_summary"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    df["system_summary"] = (
        df["system_summary"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Keep only rows where both reference and system summaries are non-empty
    df = df[(df["reference_summary"] != "") & (df["system_summary"] != "")]
    if df.empty:
        print("Summarization evaluation: no usable (reference, system) pairs after filtering.")
        return

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    rouge1_f = []
    rougel_f = []

    for _, row in df.iterrows():
        ref = row["reference_summary"]
        sys = row["system_summary"]

        scores = scorer.score(ref, sys)
        rouge1_f.append(scores["rouge1"].fmeasure)
        rougel_f.append(scores["rougeL"].fmeasure)

    print("Summarization evaluation (ROUGE-F1):")
    print(f"  ROUGE-1 F1: {sum(rouge1_f) / len(rouge1_f):.3f}")
    print(f"  ROUGE-L F1: {sum(rougel_f) / len(rougel_f):.3f}")


def eval_ner():
    df = pd.read_parquet(LAPTOPS_SPECS_NER_PARQUET)
    gold = pd.read_csv(NER_GOLD_CSV)

    merged = pd.merge(
        gold,
        df[["product_title", "brand_or_model"]],
        on="product_title",
        how="left",
    )

    gold_norm = merged["gold_brand_or_model"].fillna("").str.lower()
    pred_norm = merged["brand_or_model"].fillna("").str.lower()

    correct = (gold_norm == pred_norm) & (gold_norm != "")
    has_gold = gold_norm != ""

    precision = correct.sum() / (pred_norm != "").sum() if (pred_norm != "").sum() > 0 else 0.0
    recall = correct.sum() / has_gold.sum() if has_gold.sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("NER evaluation:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
