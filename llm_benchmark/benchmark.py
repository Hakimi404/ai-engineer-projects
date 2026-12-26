"""Benchmark DistilBERT on sentiment (SST-2) and question answering (SQuAD).

python -m llm_benchmark.benchmark
"""

import collections
import json
import re
import string
import time
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForQuestionAnswering, AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SENTIMENT = "distilbert-base-uncased-finetuned-sst-2-english"
QA = "distilbert-base-cased-distilled-squad"


def normalize(text):
    """SQuAD's rule: lower case, no punctuation, no articles, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(prediction, truth):
    return float(normalize(prediction) == normalize(truth))


def token_f1(prediction, truth):
    predicted, expected = normalize(prediction).split(), normalize(truth).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((collections.Counter(predicted) & collections.Counter(expected)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


@torch.no_grad()
def run_sentiment():
    data = load_dataset("stanfordnlp/sst2", split="validation")
    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT).to(DEVICE).eval()
    predictions = []
    start = time.perf_counter()
    for i in range(0, len(data), 64):
        batch = tokenizer(list(data[i:i + 64]["sentence"]), padding=True, truncation=True, return_tensors="pt")
        predictions += model(**batch.to(DEVICE)).logits.argmax(1).tolist()
    seconds = time.perf_counter() - start
    labels = list(data["label"])
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary")
    return {"examples": len(data), "accuracy": round(accuracy_score(labels, predictions), 4),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "examples_per_second": round(len(data) / seconds)}


@torch.no_grad()
def answer(model, tokenizer, question, context, max_answer=30):
    """Pick the best start and end over all windows of a long text."""
    inputs = tokenizer(question, context, truncation="only_second", max_length=384, stride=128,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
    offsets = inputs.pop("offset_mapping")
    inputs.pop("overflow_to_sample_mapping")
    output = model(**inputs.to(DEVICE))
    best_score, best_text = float("-inf"), ""
    for w in range(len(offsets)):
        in_context = torch.tensor([s == 1 for s in inputs.sequence_ids(w)])
        start = output.start_logits[w].cpu().masked_fill(~in_context, -1e9)
        end = output.end_logits[w].cpu().masked_fill(~in_context, -1e9)
        # Keep only spans where the end is not before the start and not too far away
        table = (start[:, None] + end[None, :]).triu().tril(max_answer - 1)
        allowed = torch.ones_like(table, dtype=torch.bool).triu().tril(max_answer - 1)
        table = table.masked_fill(~allowed, float("-inf"))
        s, e = divmod(table.argmax().item(), table.shape[1])
        if table[s, e] > best_score:
            best_score, best_text = table[s, e].item(), context[offsets[w][s][0]:offsets[w][e][1]]
    return best_text


def run_questions(count=1000):
    data = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=42).select(range(count))
    tokenizer = AutoTokenizer.from_pretrained(QA)
    model = AutoModelForQuestionAnswering.from_pretrained(QA).to(DEVICE).eval()
    exact = f1 = 0.0
    start = time.perf_counter()
    for row in data:
        prediction = answer(model, tokenizer, row["question"], row["context"])
        truths = row["answers"]["text"]
        exact += max(exact_match(prediction, t) for t in truths)
        f1 += max(token_f1(prediction, t) for t in truths)
    seconds = time.perf_counter() - start
    return {"examples": count, "exact_match": round(exact / count, 4), "f1": round(f1 / count, 4),
            "examples_per_second": round(count / seconds)}


def main():
    results = {"SST-2": run_sentiment(), "SQuAD": run_questions()}
    print(json.dumps(results, indent=2))
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
