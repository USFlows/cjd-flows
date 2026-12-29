"""Tests of the TarFlow sampling benchmark helpers (benchmarks/tarflow_sampling.py)."""

import math
import warnings

import pytest
import torch

bench = pytest.importorskip("benchmarks.tarflow_sampling")  # repository-only (not in the sdist)

from cjd_flows.bijections import TransformerAutoregressive  # noqa: E402

N, D = 16, 3


def _layer(amp):
    torch.manual_seed(0)
    layer = TransformerAutoregressive((N, D), embed_dim=16, depth=2, num_heads=2, scale=True).double()
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(amp * torch.randn_like(p))
    return layer


def test_count_passes_sequential_and_jacobi_full():
    layer = _layer(0.3)
    z = torch.randn(2, N, D, dtype=torch.float64)
    with torch.no_grad():
        assert bench._count_passes(layer, lambda: layer.inverse(z)) == (N, True)
        # tol=0: one block of N passes, no cache-filling pass, no fallback
        assert bench._count_passes(layer, lambda: layer.inverse(z, method="jacobi", tol=0.0)) == (N, False)
    # the instance patches are removed again
    assert "_invert_token" not in vars(layer) and "_block_params" not in vars(layer)
    assert "_decode_static" not in vars(layer) and "_decode_autograd" not in vars(layer)


def test_count_passes_includes_cache_filling_passes():
    layer = _layer(0.3)
    z = torch.randn(2, N, D, dtype=torch.float64)
    with torch.no_grad():
        passes, fallback = bench._count_passes(
            layer, lambda: layer.inverse(z, method="gauss_seidel", block_size=4, tol=0.0)
        )
    # 4 blocks x 4 Jacobi passes + 3 cache-filling passes of the finished blocks
    assert (passes, fallback) == (4 * 4 + 3, False)


def test_count_passes_flags_fallback():
    layer = _layer(0.3)
    z = torch.randn(2, N, D, dtype=torch.float64)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        passes, fallback = bench._count_passes(
            layer, lambda: layer.inverse(z, method="jacobi", max_iter=2)
        )
        assert fallback and passes == 2 + N  # two unconverged passes, then sequential
        # tol=0 never stops early, so max_iter < N cannot be exact: sequential at once
        passes, fallback = bench._count_passes(
            layer, lambda: layer.inverse(z, method="jacobi", tol=0.0, max_iter=2)
        )
        assert fallback and passes == N


def test_effective_block_size():
    assert bench._effective_block_size("sequential", N, None) == 1
    assert bench._effective_block_size("jacobi", N, None) == N
    assert bench._effective_block_size("gauss_seidel", N, None) == math.ceil(N / 8)
    assert bench._effective_block_size("gauss_seidel", N, 5) == 5
    assert bench._effective_block_size("gauss_seidel", N, 100) == N
    assert bench._effective_block_size("gauss_seidel", 3, None) == 1
