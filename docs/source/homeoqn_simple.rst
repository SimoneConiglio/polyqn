HomeoQN in plain words
======================

This page explains HomeoQN with pictures from mechanics and no proofs. The proofs are in
:doc:`homeomorphism`.

The idea in three sentences:

1. The **linear** constraints (bounds, thickness jumps, budget) are the walls of a box. Each wall pushes the design point
   away like a gas cushion, so the point cannot get out.
2. Inside the box, we move as with a **stiffness matrix**: it is estimated from the previous calculations, then we solve
   "stiffness × displacement = force".
3. The **nonlinear** constraints (stress, deflection, buckling) are replaced at each step by their tangent. The step
   must respect these tangents.

The example of this page
------------------------

A cantilever in two segments, loaded at the tip. We look for the two heights, :math:`h_1` at the root and
:math:`h_2` at the tip, that give the lowest mass. All quantities are dimensionless.

=================  =======================================  =============
role               formula                                  type
=================  =======================================  =============
mass               :math:`h_1 + h_2`                        objective
bounds             :math:`1 \le h_1, h_2 \le 3`             linear
height jump        :math:`h_1 - h_2 \le 0.5`                linear
tip deflection     :math:`7/h_1^3 + 1/h_2^3 \le 1`          nonlinear
=================  =======================================  =============

So there are 2 variables and 5 walls: four bounds and the height jump.

Step 1: the walls push
----------------------

Take a single variable first, :math:`0 \le x \le 10`. It is a piston between two walls, with a gas cushion on
each side. At constant temperature, the force of a cushion is inversely proportional to its thickness:

.. math:: \text{force} = \frac{\text{weight}}{\text{distance to the wall}}, \qquad \lambda = \frac{w}{s}.

The "weight" :math:`w` is the amount of gas in the cushion. **We set the weights, and the piston finds its equilibrium.**

.. figure:: _static/homeo_piston.png
   :width: 80%
   :align: center

   With weights 0.3 and 0.7, the equilibrium is at :math:`x = 3`: :math:`0.3/3 = 0.7/7 = 0.1`.

Two consequences:

- As long as a cushion holds some gas, the piston does not touch that wall. Whatever the setting, it stays in the box.
- To touch a wall, its cushion must be emptied: **active constraint = zero weight**.

With several variables it is the same. Each wall pushes at right angles to itself, and the point settles where the forces
add up to zero. This equilibrium position is written :math:`x = \Phi(w)`. It is what the theory calls the **map**,
or "weighted analytic centre".

.. math:: \underbrace{\sum_i \lambda_i\, a_i = 0}_{\text{equilibrium of forces}}, \qquad
          \underbrace{\lambda_i\, s_i = w_i}_{\text{gas law}}.

Here :math:`a_i` is the normal of wall :math:`i`, and :math:`s_i` the distance from the point to that wall.

Step 2: move the point where we want
------------------------------------

We are at equilibrium and want to move by :math:`d`. Which weights should we choose? The trick is to **keep the same
forces**. Forces that balance here also balance a little further on, since their directions do not change. We only have to
adjust the amount of gas to the new distances:

.. math:: w_i^{\text{new}} = \lambda_i \times s_i(x + d).

The point lands **exactly** at :math:`x + d`. For the piston, the force is 0.1 on each side. To go from 3 to 5, the distances
become 5 and 5, so the weights become 0.5 and 0.5.

.. figure:: _static/homeo_map.png
   :width: 100%

   The map on the five walls of the beam. Orange arrows: forces of the walls. Computed with the code of HomeoQN.

What if the requested step goes through a wall? The formula would give a negative weight, which makes no sense. We set it to
zero, and the point **slides along the wall** (picture 3) instead of getting out. This is the "curvilinear search" of the theory.

Step 3: choose the step
-----------------------

Now we must decide where to go. We know the slope of the objective, its gradient :math:`g`, but not its curvature.

- **The stiffness.** Compare two successive calculations: how far did we move, and how much did the slope change? This is a
  stiffness test, "change of force over displacement". From the last 10 tests we estimate a stiffness matrix
  :math:`B`. This is the **L-BFGS** method. No second derivative is computed.
- **The step.** Without constraints, we solve :math:`B\,d = -g`, just like :math:`K u = F`.
- **The walls.** If the step goes through a wall, we make it stop on that wall and compute the reaction. A wall
  can push but not pull: if the reaction is negative, we release it. This is the logic of **unilateral contact**.
- **The deflection.** The curve is replaced by its tangent at the current point, treated as one more wall. The tangent is not the
  curve, so we may overshoot a little and correct it at the next step.
- **The check.** A step is accepted only if it lowers a score, "mass + penalty × violations". Otherwise it is
  shortened.

Finding a step with a matrix :math:`B` and tangent constraints is the principle of a well-known method, **SQP**. HomeoQN
is therefore an SQP method whose linear constraints go through the map.

The full calculation on the beam
--------------------------------

.. figure:: _static/homeo_cantilever.png
   :width: 65%
   :align: center

   Points computed by HomeoQN. Orange area: deflection too large. Star: solution.

===========  ===========  ===========  =======  =====================  ==================================================
calculation  :math:`h_1`  :math:`h_2`  mass     deflection (limit 1)   what happens
===========  ===========  ===========  =======  =====================  ==================================================
1            2.400        2.800        5.200    0.552                  start, too heavy
2            1.746        2.097        3.843    1.423                  lighter, but the deflection is too large
3            1.958        1.737        3.695    1.123                  the deflection is being corrected
4            2.081        1.581        3.661    1.031                  the point lands on the "height jump" wall
5            2.100        1.600        3.699    1.001                  it stays on the wall while the deflection is corrected
6            2.100        1.600        3.700    1.000                  solution
===========  ===========  ===========  =======  =====================  ==================================================

The deflection limit is exceeded on the way, **the height jump never is**: this is the difference between the treatments of
the two types of constraints. At the solution, both are active.

What does the map really bring?
-------------------------------

The theory is mostly about the map, but in the nonlinear version **SQP does most of the work**. Step 3 already chooses steps that
stop on the walls, so almost nothing is left to bend. We counted the steps bent by the map:

====================================================================  ===========  ===========
version and problems                                                  steps tried  steps bent
====================================================================  ===========  ===========
linear (``homeo_qn.py``), 7 HS problems with inequalities              35           9
nonlinear (``homeo_nl.py``), 6 E1 problems with walls, 10 starts       366          0
nonlinear, structures B2, B3, Cs, D, Dr (n ≈ 100, 2 starts)            733          8
====================================================================  ===========  ===========

- In the **linear** version the map really acts: the step looks only at the nearby walls, and the map deals with the others.
- In the **nonlinear** version it is mostly a safety net: the design point always stays in the box. When the map does not bend
  the step, the new point is simply :math:`x + d`, or a shorter step in the same direction.

**The same solver without the map.** We then removed the map and changed nothing else: the new point is :math:`x + d`, shortened
if it would cross a wall. For the nonlinear version, the number of runs solved is:

=======================================================================  =======  ===========  ===========
test                                                                     runs     with map     without map
=======================================================================  =======  ===========  ===========
E1                                                                       150      150          150
structures B2, B3, Cs, D, Dr (n ≈ 100), strict / loose                   82       52 / 74      52 / 75
Cs plates, 40 more random starts on each of 4 plates, strict / loose     160      34 / 124     36 / 123
CUTEst, linear constraints only (tolerance :math:`10^{-5}`)              128      120          121
=======================================================================  =======  ===========  ===========

(Strict and loose are defined in :doc:`structures`.) On E1 the number of evaluations is the same on all 150 runs. On the structures
the total time is the same (308 s and 313 s), and so is the final objective, to 0.001 %, on 73 runs of 82. On the extra plate starts, 17 end
better without the map and 18 worse. **The map makes no measurable difference in the nonlinear version**: the results on
structures come from the SQP part.

In the linear version the map does help. On the same 128 CUTEst problems:

====================================================================  =========
version                                                               solved
====================================================================  =========
linear, with the map                                                  120
linear, without the map, step cut at the first wall                   101
linear, without the map, the step calculation sees every wall         107
nonlinear, without the map                                            121
====================================================================  =========

A stricter stopping test does not close this gap. But the map is not the only way to get this result: the nonlinear version
without it solves as many problems, with about 9 % fewer evaluations.

What remains specific to the map is on the side of the theory: every point is feasible, no false minimum is created, and the picture is simple.
Not tested without the map: structures with n ≈ 1000, the L-bracket, and CUTEst with nonlinear constraints.

The word "homeomorphism" is a little strong. It would mean "one set of weights for each point, and one point for each set". But with 5
walls and 2 variables, several sets of forces balance at the same point, as in a **statically indeterminate** structure. A set of
weights gives a single point, but a point corresponds to several sets of weights. This creates no false minimum: see corollary 5 of the
theory.

Dictionary for reading the theory
---------------------------------

===================================  ================================================================
in the theory                        in mechanics
===================================  ================================================================
polytope :math:`P`                   the box made by the linear constraints
slack :math:`s_i`                    distance from the point to wall :math:`i`
weight :math:`\hat w_i`              amount of gas in the cushion of wall :math:`i` (total: 1)
multiplier :math:`\lambda_i`         force of the wall, or support reaction
:math:`A^\top \lambda = 0`           equilibrium of forces
map :math:`\Phi`                     weights → equilibrium position
exact transport (lemma 3)            same forces, gas adjusted to the new distances
fibre (theorem 4)                    static indeterminacy: several sets of forces for one point
face alignment (theorem 6)           touching a wall = emptying its cushion
:math:`K = A^\top\Lambda S^{-1}A`    tangent stiffness of the gas cushions
metric :math:`B`, L-BFGS             stiffness of the objective, estimated from the last tests
active set                           walls in contact
merit function                       mass + penalty × violations
elastic QP                           step when the tangents contradict each other: a penalised gap is allowed
===================================  ================================================================

To read the theory next, the sections "The map", "Exact transport" (lemma 3) and "The method" are enough. The proofs can be
skipped. The figures and the calculation can be redone with ``python docs/figures/homeo_figures.py``.
