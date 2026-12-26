"""Measure energy and CO2 of text generation with GPT-2 models of different sizes.

python -m carbon_footprint.measure
"""

import json
import time
from pathlib import Path

import torch
from codecarbon import OfflineEmissionsTracker
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["distilgpt2", "gpt2", "gpt2-medium"]
PROMPTS = ["The future of clean energy", "A train to Hamburg", "In the middle of the night", "Good software"]


def measure(name, new_tokens=100, rounds=15):
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()
    inputs = tokenizer(PROMPTS, return_tensors="pt", padding=True).to(DEVICE)

    def generate():
        return model.generate(**inputs, min_new_tokens=new_tokens, max_new_tokens=new_tokens,
                              do_sample=True, pad_token_id=tokenizer.eos_token_id)

    generate()  # Warm up, so that the first model is not measured as slower
    tracker = OfflineEmissionsTracker(country_iso_code="DEU", save_to_file=False,
                                      log_level="error", measure_power_secs=1)
    tracker.start()
    start = time.perf_counter()
    for _ in range(rounds):
        generate()
    seconds = time.perf_counter() - start
    grams = tracker.stop() * 1000
    tokens = rounds * new_tokens * len(PROMPTS)
    watt_hours = tracker.final_emissions_data.energy_consumed * 1000
    return {
        "parameters_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "tokens": tokens,
        "tokens_per_second": round(tokens / seconds, 1),
        "watt_hours_per_1000_tokens": round(watt_hours / tokens * 1000, 4),
        "grams_co2_per_1000_tokens": round(grams / tokens * 1000, 4),
    }


def main():
    torch.manual_seed(42)
    results = {}
    for name in MODELS:
        results[name] = measure(name)
        print(name, results[name])
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
