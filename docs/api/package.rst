cjd_flows
=========

.. automodule:: cjd_flows
   :no-members:

The top-level package re-exports the most common objects:

.. list-table::
   :header-rows: 1

   * - Objects
     - Documented in
   * - :class:`~cjd_flows.core.Bijection`, :class:`~cjd_flows.core.Chain`,
       :class:`~cjd_flows.core.Flow`, :class:`~cjd_flows.core.BaseDistribution`,
       :class:`~cjd_flows.core.StandardNormal`,
       :class:`~cjd_flows.core.LikelihoodNotFittedWarning`
     - :doc:`core`
   * - :func:`~cjd_flows.models.USFlow`, :func:`~cjd_flows.models.VeriFlow`,
       :func:`~cjd_flows.models.TransformerFlow`,
       :func:`~cjd_flows.models.make_base`
     - :doc:`models`
   * - :class:`~cjd_flows.radial.base.RadialBase`,
       :class:`~cjd_flows.radial.base.RadialMixture`
     - :doc:`radial`
   * - :func:`~cjd_flows.train.fit`
     - :doc:`train`
   * - :func:`~cjd_flows.io.save`, :func:`~cjd_flows.io.load`
     - :doc:`io`
