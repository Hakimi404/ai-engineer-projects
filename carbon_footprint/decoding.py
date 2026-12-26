"""Show how the way of picking the next word changes the text.

python -m carbon_footprint.decoding "The train to Hamburg"
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STRATEGIES = {
    "greedy": {"do_sample": False},
    "beam search (5)": {"do_sample": False, "num_beams": 5},
    "beam search, no repeated pairs": {"do_sample": False, "num_beams": 5, "no_repeat_ngram_size": 2},
    "sampling, temperature 0.5": {"do_sample": True, "temperature": 0.5, "top_k": 50},
    "sampling, temperature 1.0": {"do_sample": True, "temperature": 1.0, "top_k": 50},
    "sampling, temperature 1.6": {"do_sample": True, "temperature": 1.6, "top_k": 0},
}


def repeated_share(text):
    """Share of word pairs that already appeared before: high means boring."""
    words = text.split()
    pairs = list(zip(words, words[1:]))
    return 1 - len(set(pairs)) / len(pairs) if pairs else 0.0


def main():
    prompt = " ".join(sys.argv[1:]) or "The train to Hamburg"
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    for name, options in STRATEGIES.items():
        torch.manual_seed(42)
        output = model.generate(**inputs, max_new_tokens=50, pad_token_id=tokenizer.eos_token_id, **options)
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        print("\n{0} ({1:.0%} repeated)\n{2}".format(name, repeated_share(text), " ".join(text.split())))


if __name__ == "__main__":
    main()
