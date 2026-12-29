"""Micro-benchmark of channel-mixing layers: CirculantDiagonalLinear vs LULinear.

Measures the trainable parameter count and the wall time of forward,
forward + backward (with the log-determinant) and inverse for channel counts
``n`` (default 64, 256, 1024) on a batch of ``(B, n)`` vectors. Prints one JSON
record per (layer, n) with ``meta = run_metadata()``. Not part of the test
suite; the numbers are not published results (see MISSION.md).

Usage::

    PYTHONPATH=src:. python benchmarks/linear_layers.py --channels 64 256 1024 --batch 4096
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from benchmarks.common import count_parameters, run_metadata
from cjd_flows.bijections.linear import CirculantDiagonalLinear, LULinear

LAYERS = {
    "lu": lambda n: LULinear((n,), identity_init=False),
    "cd_m2": lambda n: CirculantDiagonalLinear((n,), num_factors=2),
    "cd_m3": lambda n: CirculantDiagonalLinear((n,), num_factors=3),
}


def _time(fn, device: str, repeats: int) -> float:
    """Median wall time of ``fn()`` in milliseconds."""
    fn()  # warm-up
    # synchronize the device that runs the benchmark, not the current CUDA device
    cuda = torch.device(device) if device.startswith("cuda") else None
    times = []
    for _ in range(repeats):
        if cuda is not None:
            torch.cuda.synchronize(cuda)
        t0 = time.perf_counter()
        fn()
        if cuda is not None:
            torch.cuda.synchronize(cuda)
        times.append(1e3 * (time.perf_counter() - t0))
    return sorted(times)[len(times) // 2]


def _measure(layer: torch.nn.Module, x: torch.Tensor, device: str, repeats: int) -> dict:
    """Median times (ms) of forward, forward + backward (with log-det) and inverse."""

    def fwd_bwd():
        layer.zero_grad(set_to_none=True)
        (layer(x).square().mean() - layer.log_abs_det()).backward()

    with torch.no_grad():
        t_fwd = _time(lambda: layer(x), device, repeats)
        t_inv = _time(lambda: layer.inverse(x), device, repeats)
    t_train = _time(fwd_bwd, device, repeats)
    return {"forward_ms": t_fwd, "forward_backward_ms": t_train, "inverse_ms": t_inv}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--channels", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    meta = run_metadata(args.device)
    torch.manual_seed(0)
    for n in args.channels:
        x = torch.randn(args.batch, n, device=args.device)
        for name, make in LAYERS.items():
            layer = make(n).to(args.device)
            with torch.no_grad():
                for p in layer.parameters():
                    p.add_(0.1 * torch.randn_like(p))

            record = {"layer": name, "channels": n, "batch": args.batch, "params": count_parameters(layer)}
            record.update(_measure(layer, x, args.device, args.repeats))
            record["meta"] = meta
            print(json.dumps(record))


if __name__ == "__main__":
    main()
