cjd_flows.conditioners
======================

Certified Lipschitz conditioners
--------------------------------

:class:`~cjd_flows.conditioners.LipschitzMLP` stacks 1-Lipschitz sandwich
layers (:class:`~cjd_flows.conditioners.SandwichLayer`; Wang & Manchester,
*Direct Parameterization of Lipschitz-Bounded Deep Networks*, ICML 2023,
arXiv:2301.11526). Its Lipschitz constant is at most the user-chosen
``gamma`` for every parameter value, so an additive coupling built on it is
``(1 + gamma)``-bi-Lipschitz and keeps log-determinant 0.
:func:`~cjd_flows.conditioners.lipschitz_upper_bound` returns the certified
bound, and :meth:`~cjd_flows.conditioners.LipschitzMLP.to_sequential` builds an
equivalent solve-free stack for verification: the input scaling
``sqrt(gamma)`` (:class:`~cjd_flows.conditioners.ElementwiseAffine`), then per
sandwich layer ``nn.Linear(sqrt(2) Psi_k^{-1} B_k, b_k) -> ReLU ->
nn.Linear(sqrt(2) A_k^T Psi_k)``, then the output ``nn.Linear``. These are the
weights of the forward pass itself; merging them across layers as in Eq. 8
of the paper, or keeping ``exp(±d_k)`` as separate scalings, overflows or
loses terms in float32 for extreme ``d`` where the forward pass is finite.
``gamma`` lies in
``[1e-6, 100]`` (float32 round trips of the coupling stay accurate) and is
saved in the state_dict. The forward pass solves linear systems (Cayley
transform), which ONNX cannot express; :func:`~cjd_flows.export.to_onnx`
therefore replaces each conditioner by its solve-free
:meth:`~cjd_flows.conditioners.LipschitzMLP.freeze` snapshot
(:func:`~cjd_flows.conditioners.freeze_conditioners`).

.. code-block:: python

   from cjd_flows.bijections import MaskedAdditiveCoupling
   from cjd_flows.conditioners import LipschitzMLP, lipschitz_upper_bound

   t = LipschitzMLP(6, 6, hidden=(64, 64), gamma=1.0)
   coupling = MaskedAdditiveCoupling((6,), t)
   L = lipschitz_upper_bound(t)  # <= 1.0; forward and inverse are (1 + L)-Lipschitz

Reference
---------

.. automodule:: cjd_flows.conditioners
