"""The coloured MNIST dataset: what the text says about it must hold."""

from pathlib import Path

import pytest
import torch

from diffusion.data import DATASETS_2D, HELD_OUT, ColouredMNIST
from diffusion.models.text_encoder import MAX_TOKENS, VOCAB

needs_mnist = pytest.mark.skipif(not Path("data/MNIST").exists(), reason="MNIST has not been downloaded (run a training script once)")


@pytest.mark.parametrize("name", DATASETS_2D)
def test_2d_datasets(name):
    generate, classes = DATASETS_2D[name]
    x, label = generate(5000)
    assert x.shape == (5000, 2) and label.min() == 0 and label.max() == classes - 1
    assert x.abs().max() < 3.2  # fits the plots


@needs_mnist
def test_coloured_mnist_batches():
    data = ColouredMNIST(train=False)
    batch = data.batch(4000, torch.Generator().manual_seed(0))
    assert batch["image"].shape == (4000, 3, 32, 32) and batch["image"].min() >= -1 and batch["image"].max() <= 1
    assert batch["sketch"].shape == (4000, 1, 32, 32) and set(batch["sketch"].unique().tolist()) == {0.0, 1.0}
    assert (batch["colour"] != batch["background"]).all()
    pairs = set(zip(batch["label"].tolist(), batch["colour"].tolist()))
    assert not pairs & set(HELD_OUT), "a held-out (digit, colour) pair occurs in the data"
    assert len(pairs) == 10 * 8 - len(HELD_OUT)
    for caption in batch["captions"]:
        words = caption.split()
        assert 1 <= len(words) <= MAX_TOKENS and all(w in VOCAB for w in words)
    assert (batch["tokens"] != 0).any(dim=1).all()  # no empty caption: the empty prompt only arises from condition dropout
