cjd_flows.radial
================

.. automodule:: cjd_flows.radial
   :no-members:

The main classes are also importable from :mod:`cjd_flows.radial`.

Radial base distributions
-------------------------

.. automodule:: cjd_flows.radial.base

Norm distributions
------------------

.. automodule:: cjd_flows.radial.norms

Every norm distribution provides ``log_sf(r) = log P(R >= r)`` in float64,
computed directly as an upper tail (incomplete gamma and beta functions by
the continued fractions of DLMF 8.9.2 and 8.17.22, ``log_ndtr``, survival sums
of tables, tilted Gauss–Laguerre quadrature for Khinchine mixtures and
directly parametrized profiles); it backs the ``hdr_tail`` anomaly score.

Level sets
----------

.. automodule:: cjd_flows.radial.levelsets

Latent calibration and recalibration
------------------------------------

.. automodule:: cjd_flows.radial.recalibration

Geometry
--------

.. automodule:: cjd_flows.radial.geometry

Splines
-------

.. automodule:: cjd_flows.radial.splines
