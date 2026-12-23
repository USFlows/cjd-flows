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

.. automodule:: cjd_flows.bijections.autoregressive

Reshapes
--------

.. automodule:: cjd_flows.bijections.reshape
