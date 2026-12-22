# PolyQN — script of the explainer video (draft for review)

Target: 12–15 minutes, 14 scenes, 3Blue1Brown style, synthesized voice.
Every number comes from `docs/source/benchmarks.rst` or from a run replayed in the scene file.

---

## 1. Hook — ten thousand plies, never an illegal design
On screen: a 100 × 100 grid of composite panels; each panel shows four ply thicknesses as stacked
bars. Rules light up one at a time (neighbour smoothness, 15 % per orientation, ±45° balance).
A counter: 40 000 variables, 179 600 rules. Then a run: the evaluation counter stops at 14, the time
at 4.6 s; not one rule is ever violated (a green check stays on through the run).
> Forty thousand ply thicknesses. A hundred and eighty thousand design rules. A simulation that
> means nothing if a single rule is broken. This optimiser solved it in fourteen simulations, and
> every design it showed the simulation was legal. Here is how.

## 2. The difficulty, in two variables
On screen: a pentagon in the plane, contours of a Rosenbrock valley whose bottom leaves the pentagon.
A ball released at the start rolls (gradient descent) and leaves the pentagon; a red cross marks the
first illegal design.
> Shrink the problem to two variables and five rules. The valley we want to follow runs out of the
> allowed region. Follow the slope blindly and the very first step leaves it. For a simulation, that
> design is not just bad: it may not even run.
> So the question of this video: how do you use curvature, the thing that makes quasi-Newton methods
> fast, while never stepping outside?

## 3. The test cases we will come back to
On screen: four cards, each with a picture and one sentence of what makes it hard.
- Hock–Schittkowski: small classics with traps (HS36, HS37 have a worse local optimum).
- Panel sizing: sparse rules, size grows to 40 000.
- Nonlinear constraints (gemseo-nlp's benchmark): equality and inequality, up to 3 000 rules.
- The L-bracket: one stress limit per element, a re-entrant corner that concentrates stress.
> Four kinds of problems will judge the method. ...

## 4. How others do it
On screen: the same pentagon, three panels replaying real runs (figure of the Theory page).
- SLSQP: quadratic model, exact linear constraints, 20 evaluations — but a dense QP: at n = 900,
  196 s; at 10 000, its Jacobian alone would take 3.6 GB.
- MMA: separable convex approximations, always feasible, 200 evaluations and still not converged.
- L-BFGS-B: curvature, fast, but only boxes.
> Each method has one half of what we want. SLSQP has curvature and exact constraints, but dense
> algebra. MMA scales, but forgets curvature. L-BFGS-B has both, but only for boxes.

## 5. First idea: turn the polytope into a box
On screen: the simplex map deforming a square grid into a triangle (the Theory figure, animated);
then a pull-back of a linear function with a spurious minimum on a collapsed edge (non-open map).
> If only boxes are easy, map a box onto the polytope. ... The map must be open, or it creates
> minima that do not exist.

## 6. Why the box idea was not enough
On screen: three short failures, with counts: a radial map stalls at a box corner; the vertex lift
restarts and loses its curvature — evaluations grow with the face dimension.
> The lesson: keep the curvature in the design space, not in the box.

## 7. The quadratic model over the polytope
On screen: the pentagon, the L-BFGS ellipse of the model centred at the iterate, the constrained
minimiser of the ellipse on the pentagon; the step; the next ellipse. Pairs (Δx, Δg) accumulate in a
small table.
> Build a quadratic model from the last few steps and gradient changes. Minimise it over the
> pentagon. Step. Repeat.

## 8. Solving the subproblem through its dual — the toy where it is exact
On screen: 2 variables, 5 rules. Five multipliers as sliders constrained to be ≥ 0; the dual value
climbs as the projected quasi-Newton moves them; three go to zero (inactive rules), two stay
positive; the primal step is read off from them.
> A rule becomes a number, its multiplier, that can only be zero or positive. The dual problem has
> no other constraint. ...
> The inverse of the model matrix is a diagonal plus a thin low-rank term, so each dual iteration
> costs a few sparse products. Nothing of size n by n is ever built.

## 9. Feasible at every step
On screen: the ratio test: the segment from x along d, the first rule it would cross, α_max; Armijo
backtracking; every evaluated point stays inside (the real PolyQN path, 22 evaluations).
> Because the pentagon is convex, the whole segment is legal...

## 10. Nonlinear constraints: elastic rows
On screen: a curved constraint (HS71-like) next to the linear ones; its linearisation; the
multiplier box [0, μ] drawn as a slider with a lid; μ rising ×10 when the lid is hit.
Then the merit weights: one large weight → the iterates creep along the curve (191 evaluations on
HS71); Powell's weights → 18.
> A nonlinear rule is linearised and added as one more row, but its multiplier gets a lid...

## 11. Where it breaks: a constraint per element
On screen: the L-bracket mesh, stresses as colours; the count of nearly active constraints passes
the count of free variables; the dual degenerates (multipliers flicker). Fix: the interior point,
bounds out of the dual, conjugate gradients. Then the honest limit: at 80 × 80, 2 000 near-active
rows, subproblems become inexact.
> ...

## 12. Aggregation, done properly
On screen: the unified aggregation and relaxation constraint for each element, collapsed into one
KS curve; the gap between the aggregate and the true maximum; the allowable correction steps.
MMA with default asymptotes vs asymptotes held within 0.01: the first diverges to an empty design,
the second converges. PolyQN next to it.
> ...

## 13. The evidence
On screen: native tables, in this order:
- HS: 14/14 solved, reaches the reported optima on HS36/37 where SLSQP stops at a worse one.
- Panels / scaling: evaluations 8–16 whatever n up to 40 000; time under a second to 10 000.
- CUTEst: most robust on evaluations; slower than SLSQP in wall time on small problems (n ≤ 200).
- Against IPOPT_LM: 1.3× (small) to 4× (hundreds of constraints) fewer evaluations.
- L-bracket local: lower or equal volume at N = 20–50; N = 80 does not finish.
- L-bracket aggregated (thesis protocol): MMA and PolyQN volumes at N = 40 and 100.
> Wins and losses, side by side...

## 14. Back to the hook, and recap
On screen: the 40 000-variable panel run again; three lines: curvature in the design space;
the subproblem through its dual; nonlinear rules as elastic rows.
> ...

---

Open questions for review:
1. Is the hook right (panel sizing), or should it be the L-bracket?
2. Scenes 5–6 (the remapping history): keep, shorten to one scene, or drop?
3. Scene 12 depends on the aggregated N = 100 results, still running.
4. Language: English narration (Kokoro's voices are best in English), or French?
