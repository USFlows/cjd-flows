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
bound, and :meth:`~cjd_flows.conditioners.LipschitzMLP.to_sequential` builds the
equivalent ``nn.Linear`` / ReLU stack for verification. ``gamma`` lies in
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
