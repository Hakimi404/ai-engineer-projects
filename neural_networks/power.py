"""Predict the next hour of household power use with an RNN, a GRU and an LSTM.

Data: "Individual Household Electric Power Consumption", UCI (CC BY 4.0).
python -m neural_networks.power
"""

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
WINDOW = 24


def load_hourly():
    path = HERE / "data" / "power_hourly.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        archive = zipfile.ZipFile(io.BytesIO(requests.get(URL, timeout=120).content))
        with archive.open("household_power_consumption.txt") as file:
            raw = pd.read_csv(file, sep=";", na_values="?", usecols=["Date", "Time", "Global_active_power"])
        raw.index = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
        hourly = raw["Global_active_power"].resample("h").mean().interpolate()
        hourly.rename("power").to_csv(path)
    return pd.read_csv(path)["power"].to_numpy(dtype="float32")


def make_windows(series, window=WINDOW):
    """Return (samples, window, 1) inputs and the value that follows each one."""
    x = np.lib.stride_tricks.sliding_window_view(series, window)[:-1]
    return torch.tensor(x.copy()).unsqueeze(-1), torch.tensor(series[window:].copy())


class Forecaster(nn.Module):
    def __init__(self, cell, hidden=64):
        super().__init__()
        self.rnn = cell(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1]).squeeze(-1)


def train(model, x, y, epochs=10, batch_size=256):
    model.to(DEVICE).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for i in range(0, len(x), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x[idx].to(DEVICE)), y[idx].to(DEVICE)).backward()
            optimizer.step()


def main():
    torch.manual_seed(42)
    series = load_hourly()
    split = int(len(series) * 0.8)
    mean, std = series[:split].mean(), series[:split].std()
    scaled = (series - mean) / std
    x_train, y_train = make_windows(scaled[:split])
    # Start one window earlier, so that the first test hour has a full history
    x_test, y_test = make_windows(scaled[split - WINDOW:])

    def errors(prediction):
        difference = (prediction - y_test) * std
        return {"mae_kw": round(difference.abs().mean().item(), 4),
                "rmse_kw": round(difference.pow(2).mean().sqrt().item(), 4)}

    results = {
        "Same as last hour": errors(x_test[:, -1, 0]),
        "Same as yesterday": errors(x_test[:, 0, 0]),
    }
    for name, cell in [("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)]:
        model = Forecaster(cell)
        start = time.perf_counter()
        train(model, x_train, y_train)
        seconds = round(time.perf_counter() - start, 1)
        model.eval()
        with torch.no_grad():
            results[name] = {**errors(model(x_test.to(DEVICE)).cpu()), "train_seconds": seconds}
    for name, values in results.items():
        print(name, values)
    (HERE / "power_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
