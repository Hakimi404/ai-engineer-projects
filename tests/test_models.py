"""Shapes and calculations of the machine learning projects, without any download."""

import torch
from torch import nn

from clip_cifar10.compare import Autoencoder
from frankenstein_finetuning.finetune import clean, make_blocks
from llm_benchmark.benchmark import exact_match, token_f1
from neural_networks.digits import MLP, build_resnet
from neural_networks.power import Forecaster, make_windows


def test_digit_models_give_ten_scores():
    images = torch.zeros(2, 1, 28, 28)
    assert MLP()(images).shape == build_resnet().eval()(images).shape == (2, 10)


def test_windows_and_forecaster():
    x, y = make_windows(torch.arange(6.0).numpy(), window=3)
    assert x[:, :, 0].tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]] and y.tolist() == [3, 4, 5]
    for cell in (nn.RNN, nn.GRU, nn.LSTM):
        assert Forecaster(cell)(x).shape == (3,)


def test_autoencoder_compresses_and_keeps_the_size():
    images = torch.rand(2, 3, 32, 32)
    model = Autoencoder()
    assert model.encoder(images)[0].numel() == images[0].numel() // 4
    assert model(images).shape == images.shape


def test_squad_scores():
    assert exact_match("The Eiffel Tower!", "eiffel tower") == 1
    assert token_f1("in Paris", "Paris") == 2 / 3
    assert token_f1("Rome", "Paris") == 0


def test_book_is_cleaned():
    text = "Header\n*** START OF THE BOOK ***\nOne\ntwo\n\nThree\n*** END OF THE BOOK ***\nLicense"
    assert clean(text) == "One two\nThree"
    assert make_blocks(list(range(10)), size=4).shape == (2, 4)
