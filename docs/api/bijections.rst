cjd_flows.bijections
====================

.. automodule:: cjd_flows.bijections
   :no-members:

All classes below are also importable from :mod:`cjd_flows.bijections`.

Linear and elementwise layers
-----------------------------

Channel mixing layers: :class:`~cjd_flows.bijections.linear.LULinear` (dense,
``O(C²)`` parameters), :class:`~cjd_flows.bijections.linear.HouseholderLinear`
and :class:`~cjd_flows.bijections.linear.OrthogonalLinear` (orthogonal), and
:class:`~cjd_flows.bijections.linear.CirculantDiagonalLinear` (CDFlow, Feng and
Liao, NeurIPS 2025: alternating diagonal and circulant factors, ``O(mC)``
parameters, FFT forward and inverse, closed-form log-determinant and certified
condition-number bound). The circulant-diagonal layer is a restricted family
for small ``m``; it is not a default of the model builders.

.. automodule:: cjd_flows.bijections.linear

Couplings
---------

.. automodule:: cjd_flows.bijections.coupling

Autoregressive layers
---------------------

:class:`~cjd_flows.bijections.autoregressive.TransformerAutoregressive`
inverts sequentially with a key/value cache by default. ``inverse(z,
method="jacobi" | "gauss_seidel")`` uses the parallel fixed-point iteration
of GS-Jacobi sampling (Liu and Qin 2025, arXiv:2505.12849), which is exact
after at most ``block_size`` passes per block, stops early at ``tol`` (only
without gradients; ``tol=0`` never stops early, and under autograd every
block runs its full length, so gradients are exact), and falls back to sequential decoding with a ``RuntimeWarning`` if it has not
converged within ``max_iter``. The context manager
:func:`~cjd_flows.bijections.autoregressive.transformer_inverse` selects the
method for every such layer of a flow (``Flow.sample``, ``rsample``,
``generate``).

.. automodule:: cjd_flows.bijections.autoregressive

Reshapes
--------

.. automodule:: cjd_flows.bijections.reshape
