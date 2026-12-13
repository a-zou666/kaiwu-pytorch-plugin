from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(r"B:\school\huanjin\conda\Lib\site-packages")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_EXAMPLES = PROJECT_ROOT / "example" / "feature_selection"
EP_EXAMPLES = PROJECT_ROOT / "example" / "ep_mnist"
sys.path.insert(0, str(FEATURE_EXAMPLES))
sys.path.insert(0, str(EP_EXAMPLES))

from device_timing import select_device
from feature_selection_datasets import (
    build_cnn_dataset,
    build_linear_regression_dataset,
    build_sequence_dataset,
)
from feature_selection_models import TinyCNN


def test_dataset_builders_are_seeded_without_changing_global_torch_rng() -> None:
    builders = (
        build_linear_regression_dataset,
        build_cnn_dataset,
        build_sequence_dataset,
    )
    torch.manual_seed(73)
    global_rng_state = torch.random.get_rng_state().clone()
    numpy_rng_state = np.random.get_state()

    for build in builders:
        first = build(seed=19)
        second = build(seed=19)
        other = build(seed=20)

        assert torch.equal(first.inputs, second.inputs)
        assert torch.equal(first.targets, second.targets)
        assert not torch.equal(first.inputs, other.inputs)

    assert torch.equal(torch.random.get_rng_state(), global_rng_state)
    current_numpy_state = np.random.get_state()
    assert current_numpy_state[0] == numpy_rng_state[0]
    assert np.array_equal(current_numpy_state[1], numpy_rng_state[1])
    assert current_numpy_state[2:] == numpy_rng_state[2:]


def test_tiny_cnn_accepts_noncontiguous_flat_batches() -> None:
    model = TinyCNN(image_size=8)
    inputs = torch.randn(64, 2).transpose(0, 1)

    assert not inputs.is_contiguous()
    assert model(inputs).shape == (2, 2)


def test_select_device_rejects_cuda_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert select_device("cpu") == torch.device("cpu")
    try:
        select_device("cuda:0")
    except ValueError as error:
        assert "unavailable" in str(error)
    else:
        raise AssertionError("unavailable CUDA device was accepted")
