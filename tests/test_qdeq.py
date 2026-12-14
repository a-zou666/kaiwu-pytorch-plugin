"""QDEQ public interface, solver and gradient tests."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai.qdeq import _sample_coefficients


class LocalSearchSampler:
    """Deterministic stand-in for a Kaiwu optimizer that needs no license.

    Like the Kaiwu optimizers it maximises ``s^T J s`` over spins ``s``, here
    by single-spin-flip descent from a few random starts. Each start is
    returned as one solution row.
    """

    def __init__(self, restarts=4, seed=0):
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat):
        """Returns one locally optimal spin row per restart."""
        rng = np.random.default_rng(self.seed)
        coupling = (ising_mat + ising_mat.T) / 2
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self.restarts):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                # Flipping spin i changes s^T J s by -4 s_i (J s)_i.
                gain = -4.0 * spins * field
                i = int(np.argmax(gain))
                if gain[i] <= 1e-12:
                    break
                spins[i] = -spins[i]
                field += 2.0 * spins[i] * coupling[:, i]
            rows.append(spins.copy())
        return np.stack(rows)


class LinearLayer(torch.nn.Module):
    """layer(z, x) = W z + x with spectral norm 0.5, so z* = (I - W)^-1 x."""

    def __init__(self, dim=6, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        self.weight = torch.nn.Parameter(0.5 * weight / torch.linalg.matrix_norm(weight, 2))

    def forward(self, z, x):
        """Returns ``W z + x``."""
        return z @ self.weight.T + x


def solve_config(**kwargs):
    """Tight tolerances so results can be compared with the analytic solution."""
    defaults = {"f_thres": 40, "f_eps": 1e-6, "b_thres": 80, "b_eps": 1e-11}
    defaults.update(kwargs)
    return QDEQConfig(**defaults)


class TestQDEQConstruction(unittest.TestCase):
    """Exports and argument validation."""

    def test_exported_names(self):
        """QDEQ and QDEQConfig are exported by the package."""
        self.assertIn("QDEQ", plugin.__all__)
        self.assertIn("QDEQConfig", plugin.__all__)

    def test_forward_requires_sampler(self):
        """Solving the fixed point without a sampler raises."""
        with self.assertRaises(ValueError):
            QDEQ(LinearLayer(), None)(torch.zeros(1, 6, dtype=torch.float64))

    def test_rejects_unknown_stop_mode(self):
        """Unknown stop-mode names are rejected at construction."""
        with self.assertRaises(ValueError):
            QDEQ(LinearLayer(), LocalSearchSampler(), QDEQConfig(stop_mode="max"))


class TestIsingForward(unittest.TestCase):
    """The Ising forward solver reaches the analytic fixed point."""

    def setUp(self):
        self.layer = LinearLayer()
        self.x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        eye = torch.eye(6, dtype=torch.float64)
        self.exact = torch.linalg.solve(eye - self.layer.weight.detach(), self.x.T).T

    def test_converges_to_fixed_point(self):
        """Ising steps reach (I - W)^-1 x."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config()).eval()
        out = deq(self.x)
        stats = deq.get_last_stats()
        torch.testing.assert_close(out, self.exact, rtol=1e-5, atol=1e-5)
        self.assertLess(stats["forward_residual"], 1e-6)
        self.assertGreater(stats["forward_sampler_time"], 0.0)

    def test_coefficient_sampling_is_scale_invariant(self):
        """Small residuals and large finite inputs produce well-scaled finite Ising problems."""
        class CapturingSampler:
            """Returns a fixed valid spin assignment and saves the submitted matrix."""

            def __init__(self):
                self.matrices = []

            def solve(self, ising_mat):
                self.matrices.append(ising_mat.copy())
                return np.ones((1, ising_mat.shape[0]))

        sampler = CapturingSampler()
        config = QDEQConfig(num_basis=2, coeff_bits=4)
        g = torch.tensor([[0.5, 0.25], [-0.2, 0.8]], dtype=torch.float64)
        residual = torch.tensor([0.3, -0.4], dtype=torch.float64)
        results = []
        cases = (1e-6, 1e-3, 1.0, 1e3, 1e6, 1e150)
        for magnitude in cases:
            g_input, residual_input = g * magnitude, residual * magnitude
            coeff = _sample_coefficients(g_input, residual_input, sampler, config)
            self.assertIsNotNone(coeff)
            self.assertTrue(np.all(np.isfinite(coeff)))
            results.append(coeff)

        for ising_mat in sampler.matrices:
            self.assertTrue(np.all(np.isfinite(ising_mat)))
            self.assertAlmostEqual(float(np.abs(ising_mat).max()), 1.0)
        for coeff in results[1:]:
            np.testing.assert_allclose(coeff, results[0], rtol=1e-12, atol=1e-12)

    def test_coefficient_sampling_handles_varied_shapes_and_zero_inputs(self):
        """Normalization is independent of residual width and handles zero data."""
        class CapturingSampler:
            def __init__(self):
                self.matrices = []

            def solve(self, ising_mat):
                self.matrices.append(ising_mat.copy())
                return np.ones((1, ising_mat.shape[0]))

        config = QDEQConfig(num_basis=3, coeff_bits=3)
        for width in (1, 2, 17, 64):
            sampler = CapturingSampler()
            gen = torch.Generator().manual_seed(width)
            g = torch.randn(3, width, generator=gen, dtype=torch.float64)
            residual = torch.randn(width, generator=gen, dtype=torch.float64)
            coeff = _sample_coefficients(g, residual, sampler, config)
            self.assertIsNotNone(coeff)
            self.assertEqual(coeff.shape, (3,))
            self.assertTrue(np.isfinite(coeff).all())
            self.assertTrue(np.isfinite(sampler.matrices[0]).all())
            self.assertAlmostEqual(float(np.abs(sampler.matrices[0]).max()), 1.0)

        sampler = CapturingSampler()
        zero = torch.zeros(3, 11, dtype=torch.float64)
        coeff = _sample_coefficients(zero, torch.zeros(11, dtype=torch.float64), sampler, config)
        np.testing.assert_array_equal(coeff, np.zeros(3))
        self.assertEqual(sampler.matrices, [])

    def test_coefficient_sampling_is_equivariant_to_common_input_scale(self):
        """Scaling G and r together preserves the sampled coefficient solution."""
        class CapturingSampler:
            def __init__(self):
                self.matrices = []

            def solve(self, ising_mat):
                self.matrices.append(ising_mat.copy())
                return np.ones((1, ising_mat.shape[0]))

        config = QDEQConfig(num_basis=2, coeff_bits=4)
        g = torch.tensor([[0.5, 0.25], [-0.2, 0.8]], dtype=torch.float64)
        residual = torch.tensor([0.3, -0.4], dtype=torch.float64)
        baseline_sampler = CapturingSampler()
        baseline = _sample_coefficients(g, residual, baseline_sampler, config)

        for magnitude in (1e-6, 1e-3, 1.0, 1e3, 1e6):
            sampler = CapturingSampler()
            coeff = _sample_coefficients(g * magnitude, residual * magnitude, sampler, config)
            np.testing.assert_array_equal(coeff, baseline)
            np.testing.assert_allclose(sampler.matrices[0], baseline_sampler.matrices[0], rtol=1e-14, atol=1e-14)

    def test_qubo_matches_quadratic_objective_with_off_diagonal_terms(self):
        """The symmetric QUBO passed to Kaiwu preserves every cross term."""
        class CapturingSampler:
            def solve(self, ising_mat):
                return np.ones((1, ising_mat.shape[0]))

        captured = {}

        def capture_qubo(qubo_matrix):
            captured["qubo"] = np.array(qubo_matrix, copy=True)
            return np.zeros((qubo_matrix.shape[0] + 1,) * 2), 0.0

        config = QDEQConfig(num_basis=2, coeff_bits=2, coeff_range=0.7)
        g = torch.tensor([[0.7, -0.2, 0.5], [0.3, 0.8, -0.4]], dtype=torch.float64)
        residual = torch.tensor([0.6, -0.9, 0.2], dtype=torch.float64)
        with patch("kaiwu.torch_plugin.quantum_ai.qdeq.qubo_matrix_to_ising_matrix", capture_qubo):
            _sample_coefficients(g, residual, CapturingSampler(), config)

        qubo = captured["qubo"]
        np.testing.assert_allclose(qubo, qubo.T, rtol=0, atol=0)
        self.assertGreater(np.max(np.abs(qubo - np.diag(np.diag(qubo))), initial=0.0), 0.0)
        input_scale = max(g.abs().max().item(), residual.abs().max().item())
        g_scaled, residual_scaled = g / input_scale, residual / input_scale
        hess = (g_scaled @ g_scaled.T).numpy()
        grad = (g_scaled @ residual_scaled).numpy()
        scale = config.coeff_range * residual_scaled.norm().item() / np.sqrt(config.num_basis)
        offset = np.full(config.num_basis, -scale)
        weights = 2.0 * scale / (2**config.coeff_bits - 1) * 2.0 ** np.arange(config.coeff_bits)
        enc = np.kron(np.eye(config.num_basis), weights)

        # Undo the harmless positive QUBO normalization applied before conversion.
        raw = enc.T @ hess @ enc / 2 + np.diag(enc.T @ (hess @ offset + grad))
        raw_scale = np.abs(raw).max()
        np.testing.assert_allclose(qubo, raw / raw_scale, rtol=1e-14, atol=1e-14)
        for bits in range(2 ** enc.shape[1]):
            binary = np.array([(bits >> i) & 1 for i in range(enc.shape[1])], dtype=float)
            coeff = offset + enc @ binary
            expected = 0.5 * coeff @ hess @ coeff + grad @ coeff
            actual = binary @ raw @ binary + 0.5 * offset @ hess @ offset + grad @ offset
            self.assertAlmostEqual(actual, expected, places=12)

    def test_real_ising_conversion_preserves_exact_non_diagonal_objective_across_scales(self):
        """The real Kaiwu converter ranks every encoded state by the exact objective."""
        class ExhaustiveSpinSampler:
            def __init__(self):
                self.matrices = []

            def solve(self, ising_mat):
                self.matrices.append(ising_mat.copy())
                spins = np.array([
                    [1.0 if (bits >> i) & 1 else -1.0 for i in range(ising_mat.shape[0])]
                    for bits in range(2 ** ising_mat.shape[0])
                ])
                energies = np.einsum("bi,ij,bj->b", spins, ising_mat, spins)
                return spins[[int(np.argmax(energies))]]

        config = QDEQConfig(num_basis=2, coeff_bits=2, coeff_range=0.7)
        g = torch.tensor([[0.7, -0.2, 0.5], [0.3, 0.8, -0.4]], dtype=torch.float64)
        residual = torch.tensor([0.6, -0.9, 0.2], dtype=torch.float64)

        for magnitude in (1e-6, 1.0, 1e6):
            sampler = ExhaustiveSpinSampler()
            coeff = _sample_coefficients(g * magnitude, residual * magnitude, sampler, config)
            input_scale = max(g.abs().max().item(), residual.abs().max().item())
            g_scaled, residual_scaled = g / input_scale, residual / input_scale
            hess = (g_scaled @ g_scaled.T).numpy()
            grad = (g_scaled @ residual_scaled).numpy()
            scale = config.coeff_range * residual_scaled.norm().item() / np.sqrt(config.num_basis)
            offset = np.full(config.num_basis, -scale)
            weights = 2.0 * scale / (2**config.coeff_bits - 1) * 2.0 ** np.arange(config.coeff_bits)
            enc = np.kron(np.eye(config.num_basis), weights)
            raw = enc.T @ hess @ enc / 2 + np.diag(enc.T @ (hess @ offset + grad))
            qubo = raw / np.abs(raw).max()
            ising = sampler.matrices[0]
            self.assertEqual(ising.shape, (enc.shape[1] + 1, enc.shape[1] + 1))

            # Enumerate binary states and their two gauge-equivalent spin encodings.
            # QDEQ normalizes the converter output, so energies differ by a
            # positive scale and an additive constant.
            ising_energies, qubo_energies, objectives = [], [], []
            for bits in range(2 ** enc.shape[1]):
                binary = np.array([(bits >> i) & 1 for i in range(enc.shape[1])], dtype=float)
                spins = np.r_[2 * binary - 1, 1.0]
                coeff_state = offset + enc @ binary
                ising_energies.append(spins @ ising @ spins)
                qubo_energies.append(binary @ qubo @ binary)
                objectives.append(0.5 * coeff_state @ hess @ coeff_state + grad @ coeff_state)
            slope, intercept = np.polyfit(qubo_energies, ising_energies, 1)
            self.assertLess(slope, 0.0)
            np.testing.assert_allclose(
                ising_energies,
                slope * np.array(qubo_energies) + intercept,
                rtol=1e-12,
                atol=1e-12,
            )
            expected = min(objectives)
            self.assertAlmostEqual(float(0.5 * coeff @ hess @ coeff + grad @ coeff), expected, places=12)

    def test_coefficient_sampling_rejects_nonfinite_inputs(self):
        """NaN and infinity never reach the sampler."""
        class UnexpectedSampler:
            def solve(self, ising_mat):
                self.fail("sampler must not receive non-finite coefficients")

        config = QDEQConfig(num_basis=2, coeff_bits=3)
        residual = torch.ones(4, dtype=torch.float64)
        for invalid in (float("nan"), float("inf"), float("-inf")):
            g = torch.ones(2, 4, dtype=torch.float64)
            g[0, 0] = invalid
            self.assertIsNone(_sample_coefficients(g, residual, UnexpectedSampler(), config))
            g = torch.ones(2, 4, dtype=torch.float64)
            r = residual.clone()
            r[0] = invalid
            self.assertIsNone(_sample_coefficients(g, r, UnexpectedSampler(), config))


class TestImplicitGradient(unittest.TestCase):
    """Gradients equal the implicit-function-theorem gradient (I - W^T)^-1 g."""

    def setUp(self):
        self.layer = LinearLayer()
        self.x = torch.randn(3, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        self.x.requires_grad_()
        self.weight = torch.linspace(-1, 1, 18, dtype=torch.float64).view(3, 6)
        eye = torch.eye(6, dtype=torch.float64)
        self.expected = torch.linalg.solve(eye - self.layer.weight.detach().T, self.weight.T).T

    def test_gradient_matches_implicit_function_theorem(self):
        """Input and parameter gradients come from the implicit backward pass."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config())
        (deq(self.x) * self.weight).sum().backward()
        torch.testing.assert_close(self.x.grad, self.expected, rtol=1e-5, atol=1e-5)
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertGreater(deq.get_last_stats()["backward_nstep"], 0)

    def test_backward_gradient_is_finite_for_varied_batch_sizes(self):
        """Normalization changes leave implicit gradients valid across batch shapes."""
        for batch_size in (1, 2, 5):
            layer = LinearLayer()
            x = torch.randn(batch_size, 6, dtype=torch.float64, requires_grad=True)
            deq = QDEQ(layer, LocalSearchSampler(), solve_config())
            deq(x).square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_eval_mode_builds_no_implicit_graph(self):
        """Evaluation without gradients attaches no backward hook."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config()).eval()
        with torch.no_grad():
            out = deq(self.x)
        self.assertFalse(out.requires_grad)
        self.assertNotIn("backward_nstep", deq.get_last_stats())

    def test_jacobian_loss_keeps_implicit_gradient(self):
        """Adding the regulariser leaves the implicit gradient of the output unchanged."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config(jac_loss_vecs=2))
        out = deq(self.x)
        (out.sum() + deq.last_jac_loss).backward()
        eye = torch.eye(6, dtype=torch.float64)
        ones = torch.ones(6, 3, dtype=torch.float64)
        expected = torch.linalg.solve(eye - self.layer.weight.detach().T, ones).T
        torch.testing.assert_close(self.x.grad, expected, rtol=1e-5, atol=1e-5)


class TestHooksAndRegulariser(unittest.TestCase):
    """Subclass contexts and the Jacobian regulariser."""

    def test_contexts_wrap_solve_and_reattach(self):
        """solve_context wraps every no-grad call and reattach_context the final call."""
        events = []

        class Layer(torch.nn.Module):
            """Contraction that records whether each call tracks gradients."""

            def forward(self, z, x):
                """Returns ``z / 2 + x``."""
                events.append("grad" if torch.is_grad_enabled() else "nograd")
                return 0.5 * z + x

        class Recorder:
            """Context manager that records entry and exit."""

            def __init__(self, name):
                self.name = name

            def __enter__(self):
                events.append(self.name + ":enter")

            def __exit__(self, *exc):
                events.append(self.name + ":exit")

        class HookedQDEQ(QDEQ):
            """QDEQ with recording contexts."""

            def solve_context(self):
                """Records the solve phase."""
                return Recorder("solve")

            def reattach_context(self):
                """Records the final layer call."""
                return Recorder("reattach")

        HookedQDEQ(Layer(), LocalSearchSampler(), QDEQConfig(f_thres=4))(torch.randn(2, 4))
        self.assertEqual(events[0], "solve:enter")
        self.assertEqual(events[-3:], ["reattach:enter", "grad", "reattach:exit"])
        self.assertNotIn("grad", events[:-3])

    def test_jacobian_loss_estimate(self):
        """For J = I / 2 the estimate is close to 0.25."""
        z = torch.randn(4, 64, dtype=torch.float64, requires_grad=True)
        self.assertAlmostEqual(QDEQ.jacobian_loss(0.5 * z, z, vecs=50).item(), 0.25, delta=0.02)


class TestCustomForwardSolver(unittest.TestCase):
    """Subclasses can replace the forward solver and keep the implicit backward pass."""

    def test_override_solve_fixed_point(self):
        """A plain-iteration subclass needs no sampler and gets the implicit gradient."""

        class IteratedQDEQ(QDEQ):
            """QDEQ whose forward fixed point is found by plain iteration."""

            def solve_fixed_point(self, func, z0):
                """Iterates ``z <- func(z)`` a fixed number of times."""
                z = z0
                for _ in range(200):
                    z = func(z)
                return z, {"nstep": 200}

        layer = LinearLayer()
        x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
        deq = IteratedQDEQ(layer, None, solve_config())
        out = deq(x)
        eye = torch.eye(6, dtype=torch.float64)
        exact = torch.linalg.solve(eye - layer.weight.detach(), x.detach().T).T
        torch.testing.assert_close(out, exact, rtol=1e-8, atol=1e-8)

        out.sum().backward()
        ones = torch.ones(6, 3, dtype=torch.float64)
        expected = torch.linalg.solve(eye - layer.weight.detach().T, ones).T
        torch.testing.assert_close(x.grad, expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(deq.get_last_stats()["forward_nstep"], 200)


if __name__ == "__main__":
    unittest.main()
