"""Finetune DistilGPT-2 on Mary Shelley's Frankenstein with LoRA.

python -m frankenstein_finetuning.finetune
"""

import json
import math
from pathlib import Path

import requests
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://www.gutenberg.org/cache/epub/84/pg84.txt"
BASE = "distilgpt2"
PROMPT = "I looked at the creature and"


def load_text():
    path = HERE / "data" / "frankenstein.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        # write_bytes, because write_text would double the line breaks on Windows
        path.write_bytes(requests.get(URL, timeout=60).content)
    return clean(path.read_text(encoding="utf-8-sig"))


def clean(text):
    """Remove Project Gutenberg's header and footer and join wrapped lines."""
    text = text.split("*** START OF", 1)[-1].split("\n", 1)[-1].split("*** END OF", 1)[0]
    paragraphs = (" ".join(p.split()) for p in text.split("\n\n"))
    return "\n".join(p for p in paragraphs if p)


def make_blocks(ids, size=256):
    count = len(ids) // size
    return torch.tensor(ids[:count * size]).view(count, size)


@torch.no_grad()
def perplexity(model, blocks):
    model.eval()
    losses = [model(input_ids=b.to(DEVICE), labels=b.to(DEVICE)).loss.item() for b in blocks.split(4)]
    return math.exp(sum(losses) / len(losses))


@torch.no_grad()
def generate(model, tokenizer):
    model.eval()
    torch.manual_seed(7)
    inputs = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)
    output = model.generate(**inputs, max_new_tokens=50, do_sample=True, top_p=0.9, temperature=0.8,
                            repetition_penalty=1.2, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main(epochs=4):
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).to(DEVICE)
    blocks = make_blocks(tokenizer(load_text())["input_ids"])
    split = int(len(blocks) * 0.9)
    train, test = blocks[:split], blocks[split:]
    results = {"perplexity_before": round(perplexity(model, test), 2), "text_before": generate(model, tokenizer)}

    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, fan_in_fan_out=True,
                                             target_modules=["c_attn"], task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-4)
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(train)).split(4):
            batch = train[index].to(DEVICE)
            optimizer.zero_grad()
            model(input_ids=batch, labels=batch).loss.backward()
            optimizer.step()
        print("epoch {0}: perplexity {1:.2f}".format(epoch + 1, perplexity(model, test)))

    results.update(perplexity_after=round(perplexity(model, test), 2), text_after=generate(model, tokenizer),
                   trained_parameters_percent=round(100 * trainable / total, 2))
    print(json.dumps(results, indent=2))
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
