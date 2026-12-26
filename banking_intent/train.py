"""Find out what a bank customer wants: a simple network against DistilRoBERTa with LoRA.

Data: BANKING77 (Casanueva et al. 2020, CC BY 4.0), 77 kinds of questions.
python -m banking_intent.train
"""

import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
import torch
from peft import LoraConfig, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from banking_intent.privacy import mask

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{0}.csv"
BASE = "distilroberta-base"


def load(split):
    path = HERE / "data" / (split + ".csv")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        response = requests.get(URL.format(split), timeout=60)
        response.raise_for_status()
        pd.read_csv(io.StringIO(response.text)).to_csv(path, index=False)
    frame = pd.read_csv(path)
    frame["text"] = frame["text"].map(mask)
    return frame


def scores(labels, predictions):
    return {"accuracy": round(accuracy_score(labels, predictions), 4),
            "macro_f1": round(f1_score(labels, predictions, average="macro"), 4)}


def run_simple_network(train, test, classes, epochs=15):
    """TF-IDF word counts and one hidden layer."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x = torch.tensor(vectorizer.fit_transform(train["text"]).toarray(), dtype=torch.float32)
    x_test = torch.tensor(vectorizer.transform(test["text"]).toarray(), dtype=torch.float32)
    y = torch.tensor(train["label"].to_numpy())
    model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, classes)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for index in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[index].to(DEVICE)), y[index].to(DEVICE)).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(x_test.to(DEVICE)).argmax(1).cpu().tolist()


def run_roberta(train, test, classes, epochs=6):
    """DistilRoBERTa, where only small LoRA layers and the classifier are trained."""
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=classes)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, task_type="SEQ_CLS",
                                             target_modules=["query", "value"])).to(DEVICE)
    model.print_trainable_parameters()

    def encode(texts):
        return tokenizer(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEVICE)

    texts, y = train["text"].to_numpy(), torch.tensor(train["label"].to_numpy())
    steps = epochs * -(-len(texts) // 32)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(texts)).split(32):
            optimizer.zero_grad()
            loss = model(**encode(texts[index.numpy()]), labels=y[index].to(DEVICE)).loss
            loss.backward()
            optimizer.step()
            schedule.step()
        print("  epoch {0}: last loss {1:.3f}".format(epoch + 1, loss.item()))
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(test), 128):
            predictions += model(**encode(test["text"][start:start + 128])).logits.argmax(1).tolist()
    return predictions


def main():
    torch.manual_seed(42)
    train, test = load("train"), load("test")
    names = sorted(train["category"].unique())
    for frame in (train, test):
        frame["label"] = frame["category"].map({name: i for i, name in enumerate(names)})
    results = {"train_questions": len(train), "test_questions": len(test), "intents": len(names)}
    for name, run in [("TF-IDF network", run_simple_network), ("DistilRoBERTa with LoRA", run_roberta)]:
        start = time.perf_counter()
        predictions = run(train, test, len(names))
        results[name] = {**scores(test["label"], predictions), "seconds": round(time.perf_counter() - start)}
        print(name, results[name])
    # The pairs that the better model mixes up most often
    wrong = pd.DataFrame({"is": test["category"], "predicted": [names[p] for p in predictions]})
    wrong = wrong[wrong["is"] != wrong["predicted"]].value_counts().head(5)
    results["most_common_mistakes"] = [{"is": a, "predicted": b, "times": int(n)} for (a, b), n in wrong.items()]
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
