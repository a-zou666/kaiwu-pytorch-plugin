"""Focused regressions for QDEQ low-precision stopping and iteration limits."""

import sys
import importlib.util
from pathlib import Path
from types import ModuleType
from contextlib import nullcontext

import numpy
import torch

sys.path.append(r"B:\school\huanjin\conda\Lib\site-packages")
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

# Load the solver module in isolation because this focused test exercises only
# local math and the requested interpreter does not include the Kaiwu SDK.
for package_name in ("kaiwu", "kaiwu.torch_plugin", "kaiwu.torch_plugin.quantum_ai"):
    package = ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package

compat = ModuleType("kaiwu.torch_plugin._kaiwu_compat")
compat.qubo_matrix_to_ising_matrix = lambda matrix: (matrix, 0.0)
sys.modules[compat.__name__] = compat

usage_stats = ModuleType("kaiwu.torch_plugin.usage_stats")
usage_stats.kpp_caller_context = nullcontext
sys.modules[usage_stats.__name__] = usage_stats

module_name = "kaiwu.torch_plugin.quantum_ai.qdeq"
module_path = Path(__file__).resolve().parents[1] / "src/kaiwu/torch_plugin/quantum_ai/qdeq.py"
spec = importlib.util.spec_from_file_location(module_name, module_path)
qdeq = importlib.util.module_from_spec(spec)
sys.modules[module_name] = qdeq
spec.loader.exec_module(qdeq)

QDEQConfig = qdeq.QDEQConfig
_anderson_solver = qdeq._anderson_solver
_residual_norms = qdeq._residual_norms


def test_half_precision_zero_residual_has_finite_relative_norm():
    zero = torch.zeros(2, dtype=torch.float16)

    absolute, relative = _residual_norms(zero, zero)

    assert absolute == 0.0
    assert relative == 0.0


def test_anderson_respects_one_iteration_limit():
    calls = []

    def fixed_point(z):
        calls.append(None)
        return 0.5 * z + 1

    result, stats = _anderson_solver(
        fixed_point,
        torch.zeros(1, 1),
        QDEQConfig(anderson_m=2),
        threshold=1,
        eps=0.0,
    )

    assert len(calls) == 1
    assert stats["nstep"] == 1
    torch.testing.assert_close(result, torch.zeros(1, 1))


def test_anderson_checks_the_second_iteration_before_stopping():
    calls = []

    def fixed_point(z):
        calls.append(None)
        return 0.5 * z + 1

    result, stats = _anderson_solver(
        fixed_point,
        torch.zeros(1, 1),
        QDEQConfig(anderson_m=2),
        threshold=2,
        eps=0.0,
    )

    assert len(calls) == 2
    assert stats["nstep"] == 2
    torch.testing.assert_close(result, torch.ones(1, 1))
