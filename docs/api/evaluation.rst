cjd_flows.evaluation
====================

.. automodule:: cjd_flows.evaluation

Directional uniformity and spherical symmetry
---------------------------------------------

:meth:`~cjd_flows.evaluation.RadialFlowEvaluator.rayleigh_test` (mean direction) and
:meth:`~cjd_flows.evaluation.RadialFlowEvaluator.bingham_test` (anisotropy) are Sobolev tests of the
L2 directions of the latents, valid in any dimension.
:meth:`~cjd_flows.evaluation.RadialFlowEvaluator.directional_effect_sizes` reports how large a
directional deviation is, and :meth:`~cjd_flows.evaluation.RadialFlowEvaluator.test_spherical_symmetry`
combines a radial Kolmogorov-Smirnov test with the directional tests by
Fisher's method. The radial part is exact only on held-out latents when the
norm law is learnable. See the :doc:`evaluation tutorial <../tutorials/evaluation>`
for the difference between p-values and effect sizes.
