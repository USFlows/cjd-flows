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
the continued fractions of DLMF 8.9.2 and 8.17.22 and a series for small
gamma shapes, ``log_ndtr``, survival sums of tables, adaptive tilted
Clenshaw–Curtis quadrature with an error check for Khinchine mixtures, of the
mixing law's survival function above and of its CDF below the median, and
tilted Gauss–Laguerre quadrature for directly parametrized profiles); it
backs the ``hdr_tail`` anomaly score. Python scalar radii are converted
straight to float64. The Khinchine quadrature is accurate to about ``1e-14``
(relative); on plateaus of the mixing law, where neighbouring radii differ by
less, ``log_sf`` is decreasing only up to that tolerance (in the tests, up to
the float64 rounding of ``log P``). If the Khinchine quadrature does not
converge (e.g. mixing components narrower than about ``1e-10`` in ``log c``),
it warns (``RuntimeWarning``) and returns the rigorous upper bound
``min(0, log S_C)`` rather than a value of unknown direction.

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
