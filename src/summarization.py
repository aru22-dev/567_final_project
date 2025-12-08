import pandas as pd
from collections import defaultdict

from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer

from .config import ASPECT_SENTIMENT_PARQUET, ASPECT_SUMMARIES_CSV


def group_sentences_by_aspect(sent_df: pd.DataFrame):
    grouped = defaultdict(list)
    exploded = sent_df.explode("aspects").dropna(subset=["aspects"])
    for _, row in exploded.iterrows():
        grouped[row["aspects"]].append(row["sentence"])
    return grouped


def textrank_summary(sent_list: list[str], num_sentences: int = 3) -> str:
    if not sent_list:
        return ""
    text = " ".join(sent_list)
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    summary_sents = summarizer(parser.document, num_sentences)
    return " ".join(str(s) for s in summary_sents)


# Optional BART abstractive summarization
def bart_summary(sent_list: list[str], max_tokens: int = 512) -> str:
    """
    Abstractive summary using BART.
    If transformers/torch aren't available, returns empty string.
    """
    if not sent_list:
        return ""
    try:
        from transformers import BartForConditionalGeneration, BartTokenizer
        import torch
    except Exception:
        return ""

    text = " ".join(sent_list)
    text = text[:4000]

    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

    inputs = tokenizer([text], max_length=max_tokens, truncation=True, return_tensors="pt")
    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=128,
        early_stopping=True,
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def build_aspect_summaries() -> pd.DataFrame:
    print(f"Loading aspect+sentiment data from {ASPECT_SENTIMENT_PARQUET} ...")
    sent_df = pd.read_parquet(ASPECT_SENTIMENT_PARQUET)
    grouped = group_sentences_by_aspect(sent_df)

    records = []
    for aspect, sents in grouped.items():
        print(f"Summarizing aspect: {aspect} (n={len(sents)} sentences)")
        records.append(
            {
                "aspect": aspect,
                "textrank_summary": textrank_summary(sents),
                "bart_summary": bart_summary(sents),
            }
        )

    out_df = pd.DataFrame(records)
    out_df.to_csv(ASPECT_SUMMARIES_CSV, index=False)
    print(f"Saved aspect summaries to {ASPECT_SUMMARIES_CSV}")
    return out_df
