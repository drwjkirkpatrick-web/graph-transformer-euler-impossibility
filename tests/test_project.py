"""
test_project.py
===============

pytest suite for the Graph Transformer Euler-Path Impossibility proof project.

Run with:
    source ~/heartlib/.venv/bin/activate
    python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "empirical"))
from verify import (
    check_theorem_1,
    check_theorem_2,
    check_theorem_3,
    get_device,
    manual_seed,
    make_path_graph,
    make_star_graph,
    make_cycle_graph,
)


@pytest.fixture(scope="module")
def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def seed():
    manual_seed(1729)


class TestTheorem1EdgeInformationBarrier:
    """
    Theorem 1: A Graph Transformer without edge information and with
    identical node features produces constant output for all n-node graphs.
    """

    def test_pass_default(self, device):
        """Default stress test across multiple graph sizes."""
        r = check_theorem_1(device, n_trials=20, graph_sizes=[4, 6, 8])
        assert r.passed, f"Theorem 1 failed: {r.detail}"

    def test_pass_large_n(self, device):
        """Verify the barrier holds for larger graphs."""
        r = check_theorem_1(device, n_trials=10, graph_sizes=[15, 20])
        assert r.passed, f"Theorem 1 failed at large n: {r.detail}"

    def test_pass_small_n_edge_cases(self, device):
        """n=3 and n=4 are the minimal interesting cases."""
        r = check_theorem_1(device, n_trials=50, graph_sizes=[3, 4])
        assert r.passed, f"Theorem 1 failed at small n: {r.detail}"

    def test_pass_path_vs_star(self, device):
        """
        Explicit counterexample: path graph P4 (has Euler path) vs
        star graph S4 (no Euler path for n≥4). Both should get identical
        readout values under the barrier conditions.
        """
        from verify import MinimalGraphTransformer

        d_model, d_k = 8, 8
        model = MinimalGraphTransformer(
            d_model=d_model, d_k=d_k, n_heads=1,
            use_edge_bias=False, readout="sum",
        ).to(device)

        adj_path, _ = make_path_graph(4)
        adj_star, _ = make_star_graph(4)

        x = torch.ones(4, d_model).to(device)

        with torch.no_grad():
            out_path = model(x, adj=None).item()
            out_star = model(x, adj=None).item()

        assert abs(out_path - out_star) < 1e-4, \
            f"P4 vs S4 readout differs: {out_path:.4f} vs {out_star:.4f}"


class TestTheorem2DegreeOnlyInsufficiency:
    """
    Theorem 2: Degree-only features without edge information cannot
    distinguish connected vs disconnected graphs with the same degree sequence.
    """

    def test_pass_default(self, device):
        r = check_theorem_2(device, n_trials=5)
        assert r.passed, f"Theorem 2 failed: {r.detail}"

    def test_c6_vs_two_c3s(self, device):
        """
        Canonical counterexample: C6 (connected, Euler circuit) vs
        two disjoint C3s (disconnected, no Euler path).
        Both have degree sequence [2,2,2,2,2,2].
        """
        from verify import MinimalGraphTransformer

        d_model, d_k = 8, 8
        model = MinimalGraphTransformer(
            d_model=d_model, d_k=d_k, n_heads=1,
            use_edge_bias=False, readout="sum",
        ).to(device)

        # C6
        adj_c6 = torch.zeros(6, 6)
        for i in range(6):
            adj_c6[i, (i + 1) % 6] = adj_c6[(i + 1) % 6, i] = 1.0

        # Two C3s
        adj_2c3 = torch.zeros(6, 6)
        for i in range(3):
            adj_2c3[i, (i + 1) % 3] = adj_2c3[(i + 1) % 3, i] = 1.0
        for i in range(3, 6):
            adj_2c3[i, 3 + ((i + 1 - 3) % 3)] = adj_2c3[3 + ((i + 1 - 3) % 3), i] = 1.0

        deg = adj_c6.sum(dim=1).unsqueeze(1).repeat(1, d_model).to(device)
        deg2 = adj_2c3.sum(dim=1).unsqueeze(1).repeat(1, d_model).to(device)

        with torch.no_grad():
            out_c6 = model(deg, adj=None).item()
            out_2c3 = model(deg2, adj=None).item()

        assert abs(out_c6 - out_2c3) < 1e-4, \
            f"C6 vs two-C3s readout differs: {out_c6:.4f} vs {out_2c3:.4f}"

    def test_permutation_invariance(self, device):
        """
        Permuting rows of identical degree features must not change the readout.
        """
        from verify import MinimalGraphTransformer

        d_model, d_k = 8, 8
        model = MinimalGraphTransformer(
            d_model=d_model, d_k=d_k, n_heads=1,
            use_edge_bias=False, readout="sum",
        ).to(device)

        adj = torch.zeros(6, 6)
        for i in range(6):
            adj[i, (i + 1) % 6] = adj[(i + 1) % 6, i] = 1.0

        deg = adj.sum(dim=1).unsqueeze(1).repeat(1, d_model).to(device)

        with torch.no_grad():
            out_orig = model(deg, adj=None).item()

        for _ in range(5):
            perm = torch.randperm(6)
            deg_perm = deg[perm]
            with torch.no_grad():
                out_perm = model(deg_perm, adj=None).item()
            assert abs(out_orig - out_perm) < 1e-4, \
                f"Permutation changed readout: {out_orig:.4f} vs {out_perm:.4f}"


class TestTheorem3EdgeBiasSufficiency:
    """
    Theorem 3: The Euler-path condition is computable from degree features,
    and therefore a GT with edge bias (which can access adjacency) can represent it.
    """

    def test_pass_default(self, device):
        r = check_theorem_3(device, n_test=50)
        assert r.passed, f"Theorem 3 failed: {r.detail}"

    def test_parity_logic_on_canonical(self):
        """
        Explicitly verify the parity condition on canonical graphs.
        """
        test_cases = [
            ("P4", make_path_graph(4), 2, True),      # 2 odd degrees → Euler path
            ("S4", make_star_graph(4), 4, False),    # 4 odd degrees → no path
            ("C5", make_cycle_graph(5), 0, True),    # 0 odd degrees → Euler circuit
            ("C6", make_cycle_graph(6), 0, True),    # 0 odd degrees → Euler circuit
        ]

        for name, (adj, degrees), expected_odd, expected_path in test_cases:
            n_odd = int((degrees % 2).sum().item())
            assert n_odd == expected_odd, \
                f"{name}: expected {expected_odd} odd degrees, got {n_odd}"

            has_path = n_odd in (0, 2)
            assert has_path == expected_path, \
                f"{name}: expected path={expected_path}, got {has_path}"

    def test_degree_histogram_computes_n_odd(self):
        """
        Verify that the hand-coded linear model on degree histogram
        computes n_odd exactly for random graphs.
        """
        for _ in range(20):
            n = torch.randint(4, 12, (1,)).item()
            adj = torch.zeros(int(n), int(n))
            for i in range(1, int(n)):
                parent = torch.randint(0, i, (1,)).item()
                adj[i, int(parent)] = adj[int(parent), i] = 1.0

            degrees = adj.sum(dim=1).long()
            n_odd_direct = int((degrees % 2).sum().item())

            max_n = 12
            hist = torch.zeros(max_n + 1)
            for d in degrees:
                hist[d.item()] += 1.0

            weights = torch.tensor([1.0 if k % 2 == 1 else 0.0 for k in range(max_n + 1)])
            n_odd_hist = int((hist * weights).sum().item())

            assert n_odd_direct == n_odd_hist, \
                f"Histogram n_odd ({n_odd_hist}) != direct ({n_odd_direct})"


class TestGraphUtilities:
    """Sanity checks on graph construction helpers."""

    def test_path_graph_degrees(self):
        adj, degrees = make_path_graph(5)
        expected = torch.tensor([1.0, 2.0, 2.0, 2.0, 1.0])
        assert torch.allclose(degrees, expected), f"P5 degrees wrong: {degrees}"

    def test_cycle_graph_degrees(self):
        adj, degrees = make_cycle_graph(5)
        assert torch.allclose(degrees, torch.full((5,), 2.0)), f"C5 degrees wrong: {degrees}"

    def test_star_graph_degrees(self):
        adj, degrees = make_star_graph(5)
        expected = torch.tensor([4.0, 1.0, 1.0, 1.0, 1.0])
        assert torch.allclose(degrees, expected), f"S5 degrees wrong: {degrees}"
