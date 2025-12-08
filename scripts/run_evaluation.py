import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluation import eval_sentiment, eval_summarization, eval_ner

if __name__ == "__main__":
    eval_sentiment()
    eval_summarization()
    eval_ner()
