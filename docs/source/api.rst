API
===

Solver
------

.. autofunction:: polyqn.minimize

.. autofunction:: polyqn.project

.. autoclass:: polyqn.LinearConstraints
   :members: violation, equality_projector, split_multipliers

Nonlinear constraints
---------------------

.. automodule:: polyqn._sqp
   :members: minimize_nl, NonlinearRows

Building blocks
---------------

.. autoclass:: polyqn.CompactLBFGS
   :members:

.. autofunction:: polyqn.solve_dual

.. autoclass:: polyqn.DualResult
   :members:

Lift of the box onto a polytope
-------------------------------

.. automodule:: polyqn.lift
   :members:

GEMSEO plugin
-------------

.. autoclass:: polyqn.gemseo_lib.polyqn_library.PolyQNLibrary

.. autoclass:: polyqn.gemseo_lib.settings.PolyQN_Settings
   :members:
   :exclude-members: model_config, model_fields, model_computed_fields
