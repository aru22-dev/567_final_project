from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_RAW = BASE_DIR / "data" / "raw"
DATA_INTERMEDIATE = BASE_DIR / "data" / "intermediate"
DATA_GOLD = BASE_DIR / "data" / "gold"

RAW_TSV = DATA_RAW / "amazon_reviews_us_Electronics_v1_00.tsv"

LAPTOPS_PARQUET = DATA_INTERMEDIATE / "laptops.parquet"
LAPTOPS_CLEAN_PARQUET = DATA_INTERMEDIATE / "laptops_clean.parquet"
LAPTOPS_SPECS_PARQUET = DATA_INTERMEDIATE / "laptops_clean_specs.parquet"
LAPTOPS_SPECS_NER_PARQUET = DATA_INTERMEDIATE / "laptops_clean_specs_ner.parquet"

ASPECT_SENTENCES_PARQUET = DATA_INTERMEDIATE / "aspect_sentences.parquet"
ASPECT_SENTIMENT_PARQUET = DATA_INTERMEDIATE / "aspect_sentences_sentiment.parquet"
ASPECT_SUMMARIES_CSV = DATA_INTERMEDIATE / "aspect_summaries.csv"
RECOMMENDATION_EXAMPLES_CSV = DATA_INTERMEDIATE / "recommendation_examples.csv"

SENTIMENT_GOLD_CSV = DATA_GOLD / "sentiment_gold.csv"
SUMMARIZATION_GOLD_CSV = DATA_GOLD / "summarization_gold.csv"
NER_GOLD_CSV = DATA_GOLD / "ner_gold.csv"
