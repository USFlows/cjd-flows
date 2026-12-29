"""Tests of the channel-mixing micro-benchmark helpers (benchmarks/linear_layers.py)."""

import pytest
import torch

linear_layers = pytest.importorskip("benchmarks.linear_layers")  # repository-only (not in the sdist)


def test_time_synchronizes_the_selected_cuda_device(monkeypatch):
    """Regression (PR #144, finding 2): torch.cuda.synchronize() without an argument waits
    on the current device (usually cuda:0), not on the benchmarked one (e.g. cuda:1)."""
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: calls.append((a, k)))
    linear_layers._time(lambda: None, "cuda:1", repeats=3)
    assert len(calls) == 6
    for args, kwargs in calls:
        dev = args[0] if args else kwargs.get("device")
        assert torch.device(dev) == torch.device("cuda:1")


def test_time_cpu_does_not_synchronize(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("synchronize on CPU")

    monkeypatch.setattr(torch.cuda, "synchronize", boom)
    assert linear_layers._time(lambda: None, "cpu", repeats=3) >= 0.0
