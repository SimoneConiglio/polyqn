Installation
============

.. code-block:: console

   pip install polyqn             # numpy and scipy only
   pip install "polyqn[gemseo]"   # with the GEMSEO plugin
   pip install "polyqn[test,doc,bench]"

From a clone:

.. code-block:: console

   pip install -e ".[test,doc,bench]"
   pytest
   sphinx-build -W -b html docs/source docs/build/html
