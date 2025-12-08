import pandas as pd

from .config import (
    ASPECT_SENTIMENT_PARQUET,
    LAPTOPS_SPECS_NER_PARQUET,
    RECOMMENDATION_EXAMPLES_CSV,
)

# Aspects we care about
ASPECTS = ["battery", "display", "performance", "portability", "build_quality", "price_value"]

# Map words in the query -> which aspects they point to
ASPECT_KEYWORDS = {
    "battery": ["battery", "charge", "charging", "life", "power"],
    "display": ["screen", "display", "panel", "resolution"],
    "performance": ["performance", "speed", "fast", "slow", "lag"],
    "portability": ["lightweight", "light", "thin", "carry", "portable"],
    "build_quality": ["build", "build quality", "durable", "hinge", "keyboard"],
    "price_value": ["cheap", "budget", "price", "affordable", "value"],
}

SENTIMENT_TO_SCORE = {
    "positive": 1.0,
    "neutral": 0.0,
    "negative": -1.0,
}


def load_laptop_products() -> pd.DataFrame:
    """
    Load products and restrict to 'real' laptops:
    - Use laptops_clean_specs_ner.parquet
    - Keep rows that have RAM or screen size (most accessories won't)
    """
    prods = pd.read_parquet(LAPTOPS_SPECS_NER_PARQUET)

    # Define a mask for likely laptops:
    mask_laptop = (
        prods["ram_gb"].notna()
        | prods["screen_inches"].notna()
    )

    laptops = prods[mask_laptop].copy()
    laptops = laptops[["product_title"]].drop_duplicates()
    print(f"Found {len(laptops)} products considered as laptops.")
    return laptops


def load_product_aspect_scores() -> pd.DataFrame:
    """
    Build mean sentiment score per (product_title, aspect)
    from aspect_sentences_sentiment.parquet.
    """
    sent_df = pd.read_parquet(ASPECT_SENTIMENT_PARQUET)

    # Explode aspects list into rows
    sent_long = sent_df.explode("aspects")

    # Keep only our defined aspects
    sent_long = sent_long[sent_long["aspects"].isin(ASPECTS)].copy()

    # Map sentiment label -> numeric score
    sent_long["sentiment_score"] = sent_long["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0.0)

    # Aggregate: mean sentiment per (product_title, aspect)
    agg = (
        sent_long.groupby(["product_title", "aspects"], as_index=False)
        .agg(
            mean_sentiment=("sentiment_score", "mean"),
            n_sentences=("sentiment_score", "size"),
        )
    )
    return agg


def aspects_from_query(query: str) -> dict:
    """
    Given a natural language query, infer which aspects matter
    and assign weights to them.
    """
    q = query.lower()
    weights = {}

    for aspect, keywords in ASPECT_KEYWORDS.items():
        for kw in keywords:
            if kw in q:
                weights[aspect] = weights.get(aspect, 0.0) + 1.0
                break  # don't double-count same aspect

    # Fallback: if nothing matched, weight all aspects equally
    if not weights:
        weights = {a: 1.0 for a in ASPECTS}

    return weights


def score_products_for_query(scores_long: pd.DataFrame, laptops: pd.DataFrame, query: str, top_k: int = 5) -> pd.DataFrame:
    """
    Given product aspect scores and a query, compute a total
    score for each laptop and return top_k results.
    """
    weights = aspects_from_query(query)
    wanted_aspects = set(weights.keys())

    # Filter to laptop products only
    scores_laptops = scores_long.merge(laptops, on="product_title", how="inner")

    # Keep only aspects that appear in the query
    scores_laptops = scores_laptops[scores_laptops["aspects"].isin(wanted_aspects)].copy()
    if scores_laptops.empty:
        print(f"No aspect scores found for query: {query}")
        return pd.DataFrame(columns=["query", "product_title", "total_score"])

    # Apply weights
    scores_laptops["weighted"] = scores_laptops.apply(
        lambda row: row["mean_sentiment"] * weights.get(row["aspects"], 0.0),
        axis=1,
    )

    # Sum over aspects per product
    prod_scores = (
        scores_laptops.groupby("product_title", as_index=False)["weighted"]
        .sum()
        .rename(columns={"weighted": "total_score"})
    )

    # Sort descending by score
    prod_scores = prod_scores.sort_values("total_score", ascending=False).head(top_k)
    prod_scores.insert(0, "query", query)
    return prod_scores


def demo_recommendations():
    """Build example recommendations for a few hard-coded queries."""
    laptops = load_laptop_products()
    aspect_scores = load_product_aspect_scores()

    queries = [
        "lightweight laptop with great battery life and good performance",
        "cheap laptop with decent screen and build quality",
    ]

    all_recs = []
    for q in queries:
        recs = score_products_for_query(aspect_scores, laptops, q, top_k=5)
        all_recs.append(recs)

    if all_recs:
        out = pd.concat(all_recs, ignore_index=True)
    else:
        out = pd.DataFrame(columns=["query", "product_title", "total_score"])

    out.to_csv(RECOMMENDATION_EXAMPLES_CSV, index=False)
    print(f"Saved recommendations to {RECOMMENDATION_EXAMPLES_CSV}")
