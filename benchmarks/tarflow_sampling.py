"""Benchmark of the TransformerAutoregressive inverse: sequential vs Jacobi / GS-Jacobi.

Times ``inverse`` of one :class:`~cjd_flows.bijections.TransformerAutoregressive`
layer (``torch.no_grad``) for each requested method and reports the round-trip
error ``max |inverse(forward(x)) - x|``, the deviation from the sequential
inverse, the number of passes (``N`` one-token steps for ``sequential``;
block-parallel Jacobi passes plus one cache-filling pass per finished
Gauss-Seidel block otherwise), the effective block size and ``fallback``
(``true`` if a parallel method did not converge within ``--max-iter`` and the
layer decoded sequentially; time and passes then include both). The layer has random weights
perturbed by ``--perturb`` (a trained model converges differently; untrained
random weights are close to the worst case for Jacobi). The parallel methods
follow Liu and Qin, "Accelerate TarFlow Sampling with GS-Jacobi Iteration"
(arXiv:2505.12849, 2025). Prints one JSON record per method with
``meta = run_metadata()``. Not part of the test suite; the numbers are not
published results (see MISSION.md).

Usage::

    PYTHONPATH=src:. python benchmarks/tarflow_sampling.py --tokens 64 --width 256 --depth 4 \\
        --methods sequential jacobi gauss_seidel --block-size 8 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from typing import Optional, Tuple

import torch

from benchmarks.common import run_metadata
from cjd_flows.bijections.autoregressive import _DEFAULT_GS_SEGMENTS, TransformerAutoregressive


def _time(fn, device: str, repeats: int) -> float:
    """Median wall time of ``fn()`` in milliseconds."""
    fn()  # warm-up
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


def _count_passes(layer: TransformerAutoregressive, fn) -> Tuple[int, bool]:
    """Passes used by one call of ``fn`` and whether it fell back to sequential decoding.

    A pass is one call of the inversion step (a one-token step or a
    block-parallel Jacobi pass) or one cache-filling pass over a finished
    Gauss-Seidel block. ``fallback`` is ``True`` if the sequential decoder ran
    although a parallel method was requested.
    """
    count = [0]
    sequential = [False]
    inv, blk = layer._invert_token, layer._block_params
    dec_static, dec_autograd = layer._decode_static, layer._decode_autograd

    def counting_inv(*args):
        count[0] += 1
        return inv(*args)

    def counting_blk(*args, store=False):
        count[0] += int(store)  # non-storing calls are counted through _invert_token
        return blk(*args, store=store)

    def seq(dec):
        def run(*args):
            sequential[0] = True
            return dec(*args)

        return run

    layer._invert_token, layer._block_params = counting_inv, counting_blk
    layer._decode_static, layer._decode_autograd = seq(dec_static), seq(dec_autograd)
    try:
        fn()
    finally:
        for name in ("_invert_token", "_block_params", "_decode_static", "_decode_autograd"):
            delattr(layer, name)
    return count[0], sequential[0]


def _effective_block_size(method: str, tokens: int, block_size: Optional[int]) -> int:
    if method == "sequential":
        return 1
    if method == "jacobi":
        return tokens
    bs = block_size if block_size is not None else max(1, math.ceil(tokens / _DEFAULT_GS_SEGMENTS))
    return min(bs, tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, default=64, help="number of tokens N")
    parser.add_argument("--token-dim", type=int, default=12, help="features per token D")
    parser.add_argument("--width", type=int, default=128, help="embed_dim")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--scale", action="store_true", help="zero-sum log-scales (scale=True)")
    parser.add_argument("--perturb", type=float, default=0.02, help="std of the random weight perturbation")
    parser.add_argument(
        "--methods", nargs="+", default=["sequential", "jacobi", "gauss_seidel"],
        choices=["sequential", "jacobi", "gauss_seidel"],
    )
    parser.add_argument("--block-size", type=int, default=None, help="Gauss-Seidel block size (default ceil(N/8))")
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    meta = run_metadata(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    layer = TransformerAutoregressive(
        (args.tokens, args.token_dim), embed_dim=args.width, depth=args.depth, scale=args.scale
    )
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(args.perturb * torch.randn_like(p))
    layer = layer.to(device=args.device, dtype=dtype).eval()
    x = torch.randn(args.batch, args.tokens, args.token_dim, device=args.device, dtype=dtype)

    with torch.no_grad():
        z = layer(x)
        x_seq = layer.inverse(z)
        for method in args.methods:
            kw = {"method": method}
            if method != "sequential":
                kw.update(tol=args.tol, max_iter=args.max_iter)
                if method == "gauss_seidel":
                    kw["block_size"] = args.block_size
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a fallback is recorded in the JSON
                x_rec = layer.inverse(z, **kw)

                def run(kw=kw):
                    return layer.inverse(z, **kw)

                passes, sequential_ran = _count_passes(layer, run)
                inverse_ms = _time(run, args.device, args.repeats)
            record = {
                "method": method,
                "tokens": args.tokens,
                "token_dim": args.token_dim,
                "width": args.width,
                "depth": args.depth,
                "batch": args.batch,
                "scale": args.scale,
                "block_size": _effective_block_size(method, args.tokens, kw.get("block_size")),
                "dtype": args.dtype,
                "passes": passes,
                "fallback": method != "sequential" and sequential_ran,
                "inverse_ms": inverse_ms,
                "round_trip_err": (x_rec - x).abs().max().item(),
                "diff_to_sequential": (x_rec - x_seq).abs().max().item(),
                "meta": meta,
            }
            print(json.dumps(record))


if __name__ == "__main__":
    main()
