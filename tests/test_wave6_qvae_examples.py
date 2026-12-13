"""Regression checks for concrete QVAE example failures."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

# Preserve the requested import order for the shared validation environment.
sys.path.append(r"B:\school\huanjin\conda\Lib\site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "example/qvae_mnist"))

# The classifier's only plotting dependency is unrelated to fitting. Keep this
# test independent of optional animation packages imported by that helper.
plot_helpers = ModuleType("utils.helpers")
plot_helpers.plot_training_curves = lambda **_kwargs: None
sys.modules.setdefault("utils.helpers", plot_helpers)
classifier_path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
spec = importlib.util.spec_from_file_location("wave6_qvae_classifier", classifier_path)
classifier_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(classifier_module)
MLPClassifier = classifier_module.MLPClassifier


def _run_fit_with_scores(monkeypatch, scores):
    model = MLPClassifier(
        hidden_dims=[], output_dim=2, epochs_mlp=len(scores), save_path=None
    )
    train_markers = iter(range(1, len(scores) + 1))
    score_values = iter(scores)

    def train_epoch(model, *_args, **_kwargs):
        marker = next(train_markers)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(marker)
        return 50.0, 1.0

    def eval_epoch(*_args, **_kwargs):
        return next(score_values), 1.0

    monkeypatch.setattr(model, "_train_mlp_epoch", train_epoch)
    monkeypatch.setattr(model, "_eval_mlp_epoch", eval_epoch)
    x = np.arange(24, dtype=np.float32).reshape(8, 3)
    y = np.array([0, 1] * 4)
    model.fit(x, y)
    return model


def test_fit_restores_an_immutable_best_epoch_snapshot(monkeypatch):
    model = _run_fit_with_scores(monkeypatch, [100.0, 0.0])

    assert all(torch.equal(parameter, torch.ones_like(parameter)) for parameter in model.model.parameters())


def test_fit_accepts_zero_percent_validation_accuracy(monkeypatch):
    model = _run_fit_with_scores(monkeypatch, [0.0])

    assert all(torch.equal(parameter, torch.ones_like(parameter)) for parameter in model.model.parameters())
