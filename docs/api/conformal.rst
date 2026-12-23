cjd_flows.conformal
===================

Split-conformal prediction regions (CONTRA) and conformal outlier testing
with false-discovery-rate control (Bates, Candès, Lei, Romano, Sesia,
*Testing for outliers with conformal p-values*, Annals of Statistics 2023):
:func:`~cjd_flows.conformal.bh_reject` (Benjamini-Hochberg, optionally
Storey), :func:`~cjd_flows.conformal.ccv_sequence` and
:func:`~cjd_flows.conformal.conformal_pvalue_ccv` (calibration-conditional
p-values, Simes or DKWM), and :func:`~cjd_flows.conformal.conformal_outlier_test`,
whose rejection set is the complement of one latent ball. Empirical FDR and
power: :func:`cjd_flows.scores.fdr_power`.

.. code-block:: python

    from cjd_flows.conformal import conformal_outlier_test
    from cjd_flows.scores import fdr_power

    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1)  # marginal FDR <= 0.1
    res.reject, res.radius  # reject == (res.scores > res.radius)
    res_ccv = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1, delta=0.05)

.. automodule:: cjd_flows.conformal
