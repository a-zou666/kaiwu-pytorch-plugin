"""Focused regressions for concrete bugs in the BM/RBM/DBN examples."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def _load_example_module(name, relative_path):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saver_creates_checkpoint_directory(monkeypatch):
    saver_module = _load_example_module(
        "wave6_bm_example_saver", "example/bm_generation/saver.py"
    )
    directory_calls = []
    save_calls = []
    monkeypatch.setattr(
        saver_module.os,
        "makedirs",
        lambda path, exist_ok=False: directory_calls.append((path, exist_ok)),
    )
    monkeypatch.setattr(
        saver_module.torch,"save",lambda model, path: save_calls.append((model, path))
    )
    saver = saver_module.Saver.__new__(saver_module.Saver)
    saver.log_path = "unused"
    saver.save_info({"weights": torch.tensor([1.0])}, "new/checkpoints", 0, 0.0)

    assert directory_calls == [("new/checkpoints", True)]
    assert save_calls[0][1] == os.path.join("new/checkpoints", "rbm_model0.pth")


def test_unconditional_worker_preserves_all_visible_inputs(monkeypatch):
    kaiwu = types.ModuleType("kaiwu")
    kaiwu.common = SimpleNamespace(set_log_level=lambda level: None)
    torch_plugin = types.ModuleType("kaiwu.torch_plugin")
    torch_plugin.BoltzmannMachine = object
    kaiwu.torch_plugin = torch_plugin
    monkeypatch.setitem(sys.modules, "kaiwu", kaiwu)
    monkeypatch.setitem(sys.modules, "kaiwu.torch_plugin", torch_plugin)
    trainer_module = _load_example_module(
        "wave6_bm_example_trainer", "example/bm_generation/trainer.py"
    )
    seen = []

    class Model:
        def condition_sample(self, sampler, visible):
            seen.append(visible.clone())
            return visible

    visible = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    result = trainer_module.process_solve_graph_worker(
        (Model(), object(), visible, 0)
    )

    torch.testing.assert_close(seen[0], visible)
    torch.testing.assert_close(seen[1], visible)
    torch.testing.assert_close(result[1], visible)
