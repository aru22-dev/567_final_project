import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.aspects import build_aspect_sentence_df
from src.sentiment import add_sentiment_to_aspects
from src.ner_module import add_ner_fields
from src.summarization import build_aspect_summaries
from src.recommender import demo_recommendations

if __name__ == "__main__":
    build_aspect_sentence_df()
    add_sentiment_to_aspects()
    add_ner_fields()
    build_aspect_summaries()
    demo_recommendations()
