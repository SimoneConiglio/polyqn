"""PolyQN explainer video (Manim Community 0.19, skill paper-to-explainer-video).

    python docs/video/data.py                                   # real runs replayed by the scenes
    export VIDEO_VOICE_DIR=/path/to/kokoro                      # omit for a silent captioned draft
    bash scripts/render.sh <venv> docs/video/video.py out ql    # scripts/ of the skill
    bash scripts/sheets.sh out ql
    bash scripts/render.sh <venv> docs/video/video.py out qh
    bash scripts/assemble.sh out qh polyqn_explainer.mp4

Every number on screen is computed here from data.npz or quoted from docs/source/benchmarks.rst.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))

import numpy as np
from explainer import ACCENT, BAD, EXTRA_SPOKEN, GOOD, SOLVED, Narrated, text
from manim import (
    BLUE_C, DOWN, GREY_B, GREY_D, LEFT, ORIGIN, RIGHT, UL, UP, UR, WHITE, Arrow, Axes, Create,
    DashedLine, Dot, FadeIn, FadeOut, GrowFromEdge, ImageMobject, LaggedStart, Line, Polygon,
    Rectangle, ReplacementTransform, RoundedRectangle, Transform, VGroup, VMobject, Write, Cross,
    Group, ValueTracker, always_redraw, DecimalNumber, rate_functions,
)

D = np.load(HERE / "data.npz")
A5, B5 = D["pent_A"], D["pent_b"]
PQ, MMA_C, SL_C = "#4ea1ff", "#2ec4a6", ACCENT

EXTRA_SPOKEN.extend([
    (r"PolyQN", "Poly Q N"),
    (r"SLSQP", "S L S Q P"),
    (r"L-BFGS-B", "L B F G S B"),
    (r"L-BFGS", "L B F G S"),
    (r"IPOPT", "I P opt"),
    (r"MMA", "M M A"),
    (r"HS71", "H S seventy-one"),
    (r"HS36", "H S thirty-six"),
    (r"HS37", "H S thirty-seven"),
    (r"KS", "K S"),
    (r"CUTEst", "cutest"),
    (r"40 000", "forty thousand"),
    (r"179 600", "a hundred and eighty thousand"),
])


def rosen(x, y):
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


def pentagon_vertices():
    from itertools import combinations

    pts = []
    for i, j in combinations(range(5), 2):
        M = A5[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        p = np.linalg.solve(M, B5[[i, j]])
        if np.all(A5 @ p <= B5 + 1e-9):
            pts.append(p)
    pts = np.array(pts)
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


class Plane:
    """The (x1, x2) window [-1.2, 1.5] x [-1.0, 1.6] with Rosenbrock contours and the pentagon."""

    def __init__(self, width=6.0, center=ORIGIN, levels=14):
        self.ax = Axes(x_range=[-1.2, 1.5, 0.5], y_range=[-1.0, 1.6, 0.5], x_length=width,
                       y_length=width * 2.6 / 2.7, tips=False,
                       axis_config={"stroke_opacity": 0.0, "include_ticks": False}).move_to(center)
        self.levels = levels


    def contour_lines(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        X, Y = np.meshgrid(np.linspace(-1.2, 1.5, 300), np.linspace(-1.0, 1.6, 300))
        cs = plt.contour(X, Y, np.log1p(rosen(X, Y)), levels=self.levels)
        group = VGroup()
        for segs in cs.allsegs:
            for seg in segs:
                if len(seg) < 3:
                    continue
                group.add(VMobject(stroke_color=GREY_D, stroke_width=1.2).set_points_as_corners(
                    [self.ax.c2p(x, y) for x, y in seg[::2]]))
        plt.close("all")
        return group

    def pentagon(self, color=WHITE, fill=BLUE_C, opacity=0.12):
        return Polygon(*[self.ax.c2p(*p) for p in pentagon_vertices()], color=color, stroke_width=2.5,
                       fill_color=fill, fill_opacity=opacity)

    def path(self, P, color, dots=True, radius=0.045):
        line = VMobject(stroke_color=color, stroke_width=2.5).set_points_as_corners([self.ax.c2p(*p) for p in P])
        pts = VGroup(*[Dot(self.ax.c2p(*p), radius=radius, color=color) for p in P]) if dots else VGroup()
        return line, pts


# --------------------------------------------------------------------------------------------- 1
class S01Hook(Narrated):
    def construct(self):
        # a wing box: two skins, two spars, ribs
        box = VGroup(
            Polygon([-5.5, 1.2, 0], [5.5, 0.7, 0], [5.5, -0.7, 0], [-5.5, -1.2, 0], color=GREY_B, stroke_width=3),
            *[Line([x, 1.2 - 0.5 * (x + 5.5) / 11, 0], [x, -1.2 + 0.5 * (x + 5.5) / 11, 0], color=GREY_D)
              for x in np.linspace(-4.4, 4.4, 9)],
        ).shift(UP * 1.6)
        title = text("a wing box", 30, GREY_B).next_to(box, UP, buff=0.3)
        self.narrate("This is a wing box: two skins, two spars, and ribs, cut into hundreds of panels.")
        self.play(Create(box), FadeIn(title), run_time=2.5)
        self.hush()
        # the optimised thickness field of the 100 x 100 panel problem
        T = D["panel_T"]
        from matplotlib import colormaps

        norm = (T - T.min()) / (T.max() - T.min() + 1e-12)
        rgba = (colormaps["viridis"](norm) * 255).astype(np.uint8)
        img = ImageMobject(rgba).scale_to_fit_height(3.4).to_edge(LEFT, buff=0.8).shift(DOWN * 1.6)
        img.set_resampling_algorithm(0) if hasattr(img, "set_resampling_algorithm") else None
        n, m = int(D["panel_n"]), int(D["panel_m"])
        lines = VGroup(
            text(f"{n:,} ply thicknesses".replace(",", " "), 30),
            text(f"{m:,} design rules".replace(",", " "), 30),
            text("smoothness between neighbours", 22, GREY_B),
            text("at least 15 % of each orientation", 22, GREY_B),
            text("± 45° balance", 22, GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).next_to(img, RIGHT, buff=0.7)
        self.narrate("Each panel gets four ply thicknesses. On a grid of a hundred by a hundred panels, that is "
                     "forty thousand variables, and a hundred and eighty thousand design rules.")
        self.play(FadeIn(img), LaggedStart(*[FadeIn(l, shift=0.2 * RIGHT) for l in lines], lag_ratio=0.3),
                  run_time=3)
        self.hush()
        self.narrate("A rule is not a suggestion: the structural model is meaningless for a laminate that breaks one.")
        self.wait(1.0)
        self.hush()
        f = D["panel_f"]
        viol = D["panel_viol"]
        ax = Axes(x_range=[0, 15, 5], y_range=[1.1, 1.6, 0.1], x_length=4.2, y_length=2.4, tips=False,
                  axis_config={"color": GREY_B, "include_numbers": False}).to_edge(RIGHT, buff=0.5).shift(DOWN * 1.7)
        self.play(FadeOut(lines), FadeOut(title), FadeOut(box))
        xl = text("simulations", 20, GREY_B).next_to(ax, DOWN, buff=0.15)
        yl = text("objective", 20, GREY_B).next_to(ax, LEFT, buff=0.15).rotate(np.pi / 2)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl))
        counter = text("0 rules broken", 28, GOOD).next_to(ax, UP, buff=0.4)
        self.narrate(f"Here is the run. {len(f)} simulations. And at every single one of them, "
                     "not one rule is broken.")
        self.play(FadeIn(counter))
        dots = VGroup()
        for k in range(len(f)):
            d = Dot(ax.c2p(k + 1, f[k]), radius=0.05, color=PQ)
            dots.add(d)
            self.play(FadeIn(d, scale=2), run_time=0.25)
        self.hush()
        assert viol.max() <= 1e-9
        q = text("How do you use curvature, without ever stepping outside?", 34, ACCENT).to_edge(UP, buff=0.6)
        self.narrate("How do you get the speed of a quasi-Newton method, and never step outside the rules? "
                     "That is what this video is about.")
        self.play(Write(q), run_time=2)
        self.clear_all()


# --------------------------------------------------------------------------------------------- 2
class S02Difficulty(Narrated):
    def construct(self):
        pl = Plane(width=6.2, center=LEFT * 2.6)
        cont = pl.contour_lines()
        pent = pl.pentagon()
        self.narrate("Shrink the problem to two variables and five rules. The rules cut out this pentagon.")
        self.play(Create(pent), run_time=2)
        self.hush()
        self.narrate("The function is a long curved valley, and its bottom leaves the pentagon, "
                     "at the top right.")
        self.play(Create(cont), run_time=2.5)
        star = Dot(pl.ax.c2p(1, 1), color=BAD, radius=0.08)
        self.play(FadeIn(star, scale=2))
        self.hush()
        G = D["pent_gd"]
        line, _ = pl.path(G, ACCENT, dots=False)
        ball = Dot(pl.ax.c2p(*G[0]), color=ACCENT, radius=0.08)
        self.narrate("Follow the slope blindly, and you slide down the valley, and straight out of the pentagon.")
        self.play(FadeIn(ball))
        self.play(Create(line), ball.animate.move_to(pl.ax.c2p(*G[-1])), run_time=4,
                  rate_func=rate_functions.linear)
        out = Cross(scale_factor=0.18, stroke_color=BAD).move_to(pl.ax.c2p(*G[-1]))
        self.play(Create(out))
        note = VGroup(text("this design", 28), text("breaks a rule", 28, BAD),
                      text("the simulation may not even run", 22, GREY_B)).arrange(DOWN, aligned_edge=LEFT)
        note.to_edge(RIGHT, buff=0.7)
        self.play(FadeIn(note))
        self.hush()
        self.narrate("Methods that are fast use curvature, the bending of the valley. "
                     "The question is how to use it, while every point we evaluate stays inside.")
        self.wait(1)
        self.clear_all()


# --------------------------------------------------------------------------------------------- 3
class S03Cases(Narrated):
    def construct(self):
        cards = []
        specs = [
            ("Hock–Schittkowski", "small classics,\nsome with a worse local optimum", "HS36, HS37"),
            ("Panel sizing", "sparse rules,\nup to 40 000 variables", "the wing box"),
            ("Nonlinear rules", "equalities and inequalities,\nup to 3 000 of them", "gemseo-nlp benchmark"),
            ("L-bracket", "one stress limit per element,\na corner that concentrates stress", "topology optimisation"),
        ]
        for name, what, tag in specs:
            box = RoundedRectangle(width=6.0, height=2.6, corner_radius=0.2, color=GREY_B)
            body = VGroup(text(name, 32, ACCENT), text(what, 22), text(tag, 20, GREY_B)).arrange(DOWN, buff=0.2)
            body.move_to(box)
            cards.append(VGroup(box, body))
        grid = VGroup(*cards).arrange_in_grid(2, 2, buff=0.4)
        lines = [
            "Four families of problems will judge the method.",
            "Small classics from Hock and Schittkowski. Two of them have a worse local optimum that catches "
            "some solvers.",
            "Panel sizing, the wing box we just saw, with sparse rules and up to forty thousand variables.",
            "Problems with nonlinear rules as well, equalities and inequalities, from the benchmark of gemseo-nlp.",
            "And the L-bracket of topology optimisation, with one stress limit per element.",
        ]
        self.narrate(lines[0])
        self.wait(1)
        for card, line in zip(cards, lines[1:]):
            self.narrate(line)
            self.play(FadeIn(card, shift=0.2 * UP), run_time=1)
            self.hush()
        self.clear_all()


# --------------------------------------------------------------------------------------------- 4
class S04Others(Narrated):
    def construct(self):
        panels = []
        for k, (key, name, color) in enumerate((("pent_slsqp", "SLSQP", SL_C), ("pent_mma", "MMA", MMA_C))):
            pl = Plane(width=4.6, center=LEFT * 3.4 + RIGHT * 6.8 * k + DOWN * 0.4, levels=10)
            panels.append((pl, D[key], name, color))
        intro = text("how others do it", 34, GREY_B).to_edge(UP, buff=0.4)
        self.play(FadeIn(intro))
        for pl, P, name, color in panels:
            pent = pl.pentagon(fill=color)
            cont = pl.contour_lines()
            title = text(name, 30, color).next_to(pl.ax, UP, buff=0.1)
            self.play(Create(pent), Create(cont), FadeIn(title), run_time=1.5)
            line, dots = pl.path(P, color, radius=0.035)
            if name == "SLSQP":
                self.narrate("SLSQP builds a quadratic model of the function, and minimises it over the rules exactly. "
                             f"Here it needs {len(P)} evaluations.")
            else:
                self.narrate("The method of moving asymptotes replaces curvature by simple convex approximations, "
                             f"one variable at a time. It stays inside, but it zigzags: {len(P)} evaluations, "
                             "and it has not converged.")
            self.play(Create(line), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.05), run_time=3)
            cnt = text(f"{len(P)} evaluations", 24, color).next_to(pl.ax, DOWN, buff=0.1)
            self.play(FadeIn(cnt))
            self.hush()
        catch = VGroup(text("SLSQP: dense algebra. At n = 900, 196 s; at 10 000, its Jacobian alone is 3.6 GB.", 22),
                       text("MMA: no curvature, many iterations.", 22),
                       text("L-BFGS-B: curvature and scale, but only for boxes.", 22)).arrange(DOWN, aligned_edge=LEFT)
        catch.to_edge(DOWN, buff=0.25)
        self.narrate("Each has half of what we want. SLSQP has curvature and exact rules, but dense algebra: "
                     "at nine hundred variables it takes over three minutes, and at ten thousand its matrices "
                     "would not fit in memory. MMA scales, but forgets curvature.")
        self.play(FadeIn(catch[0]), FadeIn(catch[1]))
        self.hush()
        self.narrate("And L-BFGS-B has curvature and scale, but it only accepts bounds, a box.")
        self.play(FadeIn(catch[2]))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 5
class S05Box(Narrated):
    def construct(self):
        from polyqn.lift import simplex_map

        s = np.linspace(0, 1, 41)
        L, R = LEFT * 3.4, RIGHT * 3.0
        size = 4.0

        def to_scene(p, c):
            return c + (p[0] - 0.5) * size * RIGHT + (p[1] - 0.5) * size * UP

        grid_sq, grid_tri = VGroup(), VGroup()
        for v in np.linspace(0, 1, 9):
            for pts, col in ((np.c_[np.full_like(s, v), s], PQ), (np.c_[s, np.full_like(s, v)], ACCENT)):
                grid_sq.add(VMobject(stroke_color=col, stroke_width=2).set_points_as_corners([to_scene(p, L) for p in pts]))
                lam = np.array([simplex_map(p) for p in pts])
                grid_tri.add(VMobject(stroke_color=col, stroke_width=2).set_points_as_corners([to_scene(p, R) for p in lam]))
        self.narrate("If only boxes are easy, why not map a box onto the polytope, and let L-BFGS-B work in the box?")
        self.play(Create(grid_sq), run_time=2)
        self.hush()
        arrow = Arrow(L + RIGHT * 2.3, R + LEFT * 2.3, color=GREY_B)
        self.narrate("This map sends the unit square onto a triangle, smoothly, face onto face, and one to one.")
        self.play(Create(arrow), ReplacementTransform(grid_sq.copy(), grid_tri), run_time=3)
        self.hush()
        self.narrate("It must also be open: a small neighbourhood must land on a neighbourhood. "
                     "Otherwise the pulled-back problem gets minima that the real one does not have.")
        self.wait(1)
        self.hush()
        lessons = VGroup(
            text("what the experiments taught", 28, ACCENT),
            text("radial maps: not smooth at the boundary, L-BFGS-B stalls at corners", 22),
            text("vertex lift: exact, but every restart loses the curvature", 22),
            text("keep the curvature in the design space", 26, GOOD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).to_edge(DOWN, buff=0.3)
        self.play(grid_tri.animate.scale(0.6).to_edge(UP), FadeOut(grid_sq), FadeOut(arrow))
        self.narrate("We built such maps and tested them. Radial maps are not smooth on the boundary, "
                     "and the solver stalls at corners.")
        self.play(FadeIn(lessons[0]), FadeIn(lessons[1]))
        self.hush()
        self.narrate("An exact vertex lift works, but each time it grows, the solver restarts and forgets "
                     "everything it learnt about curvature.")
        self.play(FadeIn(lessons[2]))
        self.hush()
        self.narrate("The lesson: keep the curvature in the design space itself, and deal with the rules "
                     "somewhere else.")
        self.play(FadeIn(lessons[3]))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 6
class S06Model(Narrated):
    def construct(self):
        pl = Plane(width=6.4, center=LEFT * 2.6)
        self.add(pl.contour_lines(), pl.pentagon())
        P = D["pent_polyqn"]
        f = lambda p: rosen(*p)
        self.narrate("Here is the idea. At the current design, build a quadratic model of the function, "
                     "a bowl that matches its value, its slope, and an estimate of its bending.")
        cur = Dot(pl.ax.c2p(*P[0]), color=PQ, radius=0.07)
        self.play(FadeIn(cur, scale=2))
        self.hush()
        table = VGroup(text("pairs remembered", 24, GREY_B)).arrange(DOWN)
        table.to_edge(RIGHT, buff=0.6).shift(UP * 2.5)
        rows = VGroup()
        self.narrate("The bending is learnt from the last few steps: how much the gradient changed when we moved. "
                     "That is L-BFGS, a limited-memory quasi-Newton matrix.")
        self.play(FadeIn(table))
        self.hush()
        self.narrate("Minimise the bowl over the pentagon, step there, and learn one more pair. Repeat.")
        for k in range(1, len(P)):
            seg = Line(pl.ax.c2p(*P[k - 1]), pl.ax.c2p(*P[k]), color=PQ, stroke_width=3)
            d = Dot(pl.ax.c2p(*P[k]), color=PQ, radius=0.045)
            anims = [Create(seg), FadeIn(d)]
            if k <= 6:
                dx = P[k] - P[k - 1]
                row = text(f"Δx = ({dx[0]:+.2f}, {dx[1]:+.2f})", 20).next_to(table if not rows else rows[-1], DOWN, buff=0.12)
                rows.add(row)
                anims.append(FadeIn(row))
            self.play(*anims, run_time=0.6 if k < 8 else 0.25)
        self.hush()
        res = text(f"{len(P)} evaluations, all inside, f = {f(P[-1]):.4f}", 26, PQ).to_edge(DOWN, buff=0.4)
        self.narrate(f"{len(P)} evaluations, about as many as SLSQP, and every one of them inside the pentagon. "
                     "What remains is to minimise the bowl over the rules cheaply, with forty thousand variables.")
        self.play(FadeIn(res))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 7
class S07Dual(Narrated):
    def construct(self):
        # toy subproblem: min g.d + 1/2 d.B d  s.t.  A5 (x + d) <= B5, at x = an iterate of the run
        x = D["pent_polyqn"][-4]  # an iterate on the boundary of the pentagon
        g = np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
        B = np.array([[30.0, -12.0], [-12.0, 10.0]])
        H = np.linalg.inv(B)
        s = B5 - A5 @ x
        z = np.zeros(5)
        Q = A5 @ H @ A5.T
        hist = [z.copy()]
        for _ in range(80):  # projected gradient on the dual: min 1/2 (g + A'z)' H (g + A'z) + z's
            grad = A5 @ H @ (g + A5.T @ z) + s
            z = np.maximum(z - grad / np.linalg.norm(Q, 2), 0.0)
            hist.append(z.copy())
        hist = np.array(hist)
        d = -H @ (g + A5.T @ z)
        names = ["rule 1", "rule 2", "rule 3", "rule 4", "rule 5"]
        ax_w = 0.9
        base = DOWN * 1.8 + LEFT * 2.5
        scale = 2.8 / max(hist.max(), 1e-9)
        bars = VGroup()
        labels = VGroup()
        for i in range(5):
            b = Rectangle(width=ax_w * 0.7, height=0.01, fill_color=ACCENT, fill_opacity=0.9, stroke_width=0)
            b.move_to(base + RIGHT * i * ax_w, aligned_edge=DOWN)
            bars.add(b)
            labels.add(text(names[i], 18, GREY_B).next_to(base + RIGHT * i * ax_w, DOWN, buff=0.15))
        floor = Line(base + LEFT * 0.5, base + RIGHT * 4.6, color=GREY_B)
        title = text("one number per rule: its multiplier, never negative", 28).to_edge(UP, buff=0.5)
        self.narrate("Every rule gets a number, its multiplier: how hard the rule pushes back. "
                     "A multiplier can be zero, or positive, nothing else.")
        self.play(FadeIn(title), Create(floor), FadeIn(labels), FadeIn(bars))
        self.hush()
        formula = VGroup(text("dual problem:", 24, GREY_B),
                         text("only the bounds  z ≥ 0", 26, GOOD),
                         text("step  d = −H (g + Aᵀz)", 24),
                         text("H = diagonal + thin low-rank", 24)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        formula.to_edge(RIGHT, buff=0.6)
        self.narrate("Optimising over the multipliers is the dual problem. Its only constraints are these "
                     "signs, a box again, the easy kind.")
        self.play(FadeIn(formula[0]), FadeIn(formula[1]))
        tr = ValueTracker(0)

        def bar_heights():
            k = int(tr.get_value())
            group = VGroup()
            for i in range(5):
                h = max(hist[k, i] * scale, 0.01)
                r = Rectangle(width=ax_w * 0.7, height=h, fill_color=GOOD if hist[-1, i] > 1e-9 else ACCENT,
                              fill_opacity=0.9, stroke_width=0)
                r.move_to(base + RIGHT * i * ax_w, aligned_edge=DOWN)
                group.add(r)
            return group

        live = always_redraw(bar_heights)
        self.remove(bars)
        self.add(live)
        self.play(tr.animate.set_value(len(hist) - 1), run_time=5, rate_func=rate_functions.ease_out_cubic)
        self.hush()
        active = [i + 1 for i in range(5) if z[i] > 1e-9]
        self.narrate(f"Here, at one iterate of the run, {len(active)} rule{'s' if len(active) != 1 else ''} push back; "
                     "the others drop to zero. The step is read off from the multipliers.")
        self.play(FadeIn(formula[2]))
        self.hush()
        self.narrate("And the inverse of the L-BFGS matrix is a diagonal plus a thin low-rank term. "
                     "So a dual iteration is a few sparse products with the rules. Nothing of size n by n is "
                     "ever built: forty thousand variables cost about as much as forty thousand numbers.")
        self.play(FadeIn(formula[3]))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 8
class S08Feasible(Narrated):
    def construct(self):
        pl = Plane(width=6.4, center=LEFT * 2.2)
        self.add(pl.contour_lines(), pl.pentagon())
        P = D["pent_polyqn"]
        x = P[1]
        d = (np.array([1.0, 1.0]) - x) * 1.4  # an illustrative model direction, towards the valley's end
        A, b = A5, B5
        Ad = A @ d
        alpha_max = min(((b - A @ x)[Ad > 0] / Ad[Ad > 0]).min(), 1.0)
        p0, p1 = pl.ax.c2p(*x), pl.ax.c2p(*(x + d))
        self.narrate("Now the step. From the current design, the model points in a direction.")
        dot = Dot(p0, color=PQ, radius=0.07)
        arr = Arrow(p0, p1, buff=0, color=GREY_B)
        self.play(FadeIn(dot), Create(arr))
        self.hush()
        cut = Dot(pl.ax.c2p(*(x + alpha_max * d)), color=ACCENT, radius=0.07)
        self.narrate("Walk along it, and find the first rule you would cross. That fixes the longest step allowed.")
        self.play(FadeIn(cut, scale=2))
        self.hush()
        self.narrate("Because the pentagon is convex, the whole segment up to there is legal. "
                     "So every trial point, even a rejected one, satisfies every rule.")
        seg = Line(p0, cut.get_center(), color=GOOD, stroke_width=6)
        self.play(Create(seg))
        self.hush()
        note = VGroup(text("ratio test on the rules", 24, ACCENT), text("then backtracking on f", 24),
                      text("usually the full step:", 22, GREY_B), text("one simulation per iteration", 22, GREY_B))
        note.arrange(DOWN, aligned_edge=LEFT).to_edge(RIGHT, buff=0.5)
        self.narrate("In practice the full step is almost always accepted: one simulation per iteration.")
        self.play(FadeIn(note))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 9
class S09Elastic(Narrated):
    def construct(self):
        title = text("nonlinear rules: one more row, with a lid", 30).to_edge(UP, buff=0.4)
        self.play(FadeIn(title))
        ax = Axes(x_range=[0, 3, 1], y_range=[0, 3, 1], x_length=5, y_length=5, tips=False,
                  axis_config={"color": GREY_D}).to_edge(LEFT, buff=0.8).shift(DOWN * 0.4)
        curve = ax.plot(lambda t: 2.4 / (t + 0.5), x_range=[0.4, 3], color=WHITE)
        x0 = 1.2
        y0 = 2.4 / (x0 + 0.5)
        slope = -2.4 / (x0 + 0.5) ** 2
        tangent = ax.plot(lambda t: y0 + slope * (t - x0), x_range=[0.3, 2.3], color=ACCENT)
        self.narrate("A nonlinear rule, like a stress limit, is curved. At the current design we replace it "
                     "by its tangent, its linearisation, and add it as one more row of the subproblem.")
        self.play(Create(ax), Create(curve))
        self.play(Create(tangent), FadeIn(Dot(ax.c2p(x0, y0), color=ACCENT)))
        self.hush()
        # multiplier slider with a lid
        base = RIGHT * 1.9 + DOWN * 2.2
        rail = Line(base, base + UP * 3.6, color=GREY_B)
        lid = Line(base + UP * 2.4 + LEFT * 0.4, base + UP * 2.4 + RIGHT * 0.4, color=BAD, stroke_width=6)
        knob = Dot(base, color=GOOD, radius=0.12)
        lab = text("multiplier w", 22).next_to(rail, DOWN)
        lidlab = text("lid μ", 22, BAD).next_to(lid, RIGHT)
        self.narrate("Its multiplier also lives in a box, between zero and a lid, mu. If the linearised rules "
                     "contradict each other, the multiplier just sits on the lid, and the step minimises the "
                     "violation instead of failing.")
        self.play(Create(rail), FadeIn(lab), Create(lid), FadeIn(lidlab), FadeIn(knob))
        self.play(knob.animate.move_to(base + UP * 2.4), run_time=1.5)
        self.hush()
        self.narrate("If it sits on the lid while the rule is still violated, the lid goes up by ten.")
        self.play(lid.animate.shift(UP * 1.0), lidlab.animate.shift(UP * 1.0), run_time=1)
        self.play(knob.animate.move_to(base + UP * 2.9))
        self.hush()
        bars_ax = RIGHT * 5.0 + DOWN * 2.2
        h1, h2 = 191 / 191 * 3.4, 18 / 191 * 3.4
        r1 = Rectangle(width=0.7, height=h1, fill_color=BAD, fill_opacity=0.85, stroke_width=0).move_to(bars_ax, aligned_edge=DOWN)
        r2 = Rectangle(width=0.7, height=h2, fill_color=GOOD, fill_opacity=0.85, stroke_width=0).move_to(bars_ax + RIGHT * 1.2, aligned_edge=DOWN)
        t1 = text("191", 22).next_to(r1, UP, buff=0.08)
        t2 = text("18", 22).next_to(r2, UP, buff=0.08)
        c1 = text("one big\nweight", 18, GREY_B).next_to(r1, DOWN, buff=0.1)
        c2 = text("Powell's\nweights", 18, GREY_B).next_to(r2, DOWN, buff=0.1)
        self.narrate("Which steps to accept is decided by a penalty function, weighted rule by rule. "
                     "Weight everything by the lid, and on HS71 the iterates creep along the curved rule: "
                     "a hundred and ninety-one evaluations.")
        self.play(GrowFromEdge(r1, DOWN), FadeIn(t1), FadeIn(c1))
        self.hush()
        self.narrate("Let each weight follow its own multiplier, as SLSQP does, and it takes eighteen.")
        self.play(GrowFromEdge(r2, DOWN), FadeIn(t2), FadeIn(c2))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 10
class S10Local(Narrated):
    def construct(self):
        img = ImageMobject(str(HERE.parent / "source" / "_static" / "lbracket_designs.png"))
        img.scale_to_fit_height(4.3).to_edge(UP, buff=0.25)
        self.narrate("The hardest case: the L-bracket, with one stress limit per element. "
                     "A fully stressed design has more nearly active rules than free variables.")
        self.play(FadeIn(img), run_time=1.5)
        self.hush()
        rows = VGroup(
            text("N = 20 to 50: PolyQN volume lower or equal to IPOPT's, 250 to 1 600 local rules", 22),
            text("the dual degenerates  →  interior point, bounds out of the dual", 22, ACCENT),
            text("N = 50: 1 554 s, against 2 191 s for IPOPT", 22, GOOD),
            text("N = 80: 2 000 near-active rules, inexact subproblems, budget not reached", 22, BAD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).to_edge(DOWN, buff=0.3)
        self.narrate("Without any aggregation, PolyQN finds lower or equal volumes than IPOPT on grids up to "
                     "fifty by fifty.")
        self.play(FadeIn(rows[0]))
        self.hush()
        self.narrate("But the dual becomes degenerate: too many rules for too few variables. So the same "
                     "subproblem is solved by an interior point instead, where the bounds only add to a diagonal.")
        self.play(FadeIn(rows[1]))
        self.hush()
        self.narrate("Solved with conjugate gradients, without forming the matrix, it beats IPOPT in time at fifty "
                     "by fifty.")
        self.play(FadeIn(rows[2]))
        self.hush()
        self.narrate("And here is where it breaks. At eighty by eighty, two thousand rules are nearly active, the "
                     "preconditioner no longer covers them, and the run does not finish. Each iteration also "
                     "needs one adjoint per rule.")
        self.play(FadeIn(rows[3]))
        self.clear_all()


# --------------------------------------------------------------------------------------------- 11
class S11Aggregation(Narrated):
    def construct(self):
        title = text("aggregation, done properly", 32).to_edge(UP, buff=0.4)
        self.play(FadeIn(title))
        rng = np.random.default_rng(3)
        g = np.sort(rng.normal(-0.4, 0.25, 40))
        g[-1] = 0.18
        P = 16.0
        ks = g.max() + np.log(np.mean(np.exp(P * (g - g.max())))) / P
        ax = Axes(x_range=[0, 41, 10], y_range=[-1.2, 0.4, 0.4], x_length=6.5, y_length=3.6, tips=False,
                  axis_config={"color": GREY_D}).to_edge(LEFT, buff=0.6).shift(DOWN * 0.3)
        dots = VGroup(*[Dot(ax.c2p(i + 1, v), radius=0.05, color=PQ) for i, v in enumerate(g)])
        self.narrate("The usual way to scale is to aggregate: one smooth function that tracks the largest of "
                     "all the element violations. Its gradient costs a single adjoint.")
        self.play(Create(ax), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.03))
        mx = DashedLine(ax.c2p(0, g.max()), ax.c2p(41, g.max()), color=BAD)
        kl = DashedLine(ax.c2p(0, ks), ax.c2p(41, ks), color=ACCENT)
        self.play(Create(mx), Create(kl))
        lab = VGroup(text("largest violation", 20, BAD).next_to(mx, RIGHT, buff=0.1),
                     text("lower-bound KS", 20, ACCENT).next_to(kl, RIGHT, buff=0.1))
        self.play(FadeIn(lab))
        self.hush()
        self.narrate("The lower-bound KS function sits below the true maximum, so the allowable is corrected after "
                     "each convergence, as in Le and Norato's method, until the largest stress hits its limit.")
        self.wait(1)
        self.hush()
        self.play(FadeOut(VGroup(ax, dots, mx, kl, lab)))
        rows = VGroup(
            text("MMA, asymptotes within 0.5 to 0.02: diverges to an empty design", 22, BAD),
            text("gradients checked by finite differences: correct", 22, GREY_B),
            text("one step of 0.01 can raise the aggregate from 0.1 to 2", 22, GREY_B),
            text("MMA, asymptotes within 0.01 and 10⁻⁴: converges", 22, GOOD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(title, DOWN, buff=0.5)
        self.narrate("With the unified aggregation and relaxation constraint, the method of moving asymptotes "
                     "diverged at first, to an empty design.")
        self.play(FadeIn(rows[0]))
        self.hush()
        self.narrate("The gradients were right. The function is the problem: where elements are being removed, "
                     "a tiny step can multiply the aggregate by twenty.")
        self.play(FadeIn(rows[1]), FadeIn(rows[2]))
        self.hush()
        self.narrate("Keep the asymptotes very close to the current point, and MMA converges.")
        self.play(FadeIn(rows[3]))
        self.hush()
        self.clear_all()


# --------------------------------------------------------------------------------------------- 12
class S12Evidence(Narrated):
    def construct(self):
        title = text("the evidence: wins and losses", 32).to_edge(UP, buff=0.35)
        self.play(FadeIn(title))
        items = [
            ("Hock–Schittkowski", "14 of 14 solved; reported optima on HS36 and HS37", GOOD),
            ("Panels, up to 40 000 variables", "8 to 16 evaluations, whatever the size", GOOD),
            ("CUTEst, n ≤ 200", "most robust on evaluations; slower than SLSQP in time", ACCENT),
            ("Against IPOPT_LM", "1.3 to 4 times fewer evaluations", GOOD),
            ("L-bracket, local rules", "lower volumes up to 50 × 50; 80 × 80 does not finish", ACCENT),
            ("L-bracket, aggregated", "PolyQN fewer simulations; MMA lower volume at 100 × 100", ACCENT),
        ]
        rows = VGroup()
        for name, res, col in items:
            rows.add(VGroup(text(name, 28, col), text(res, 26)).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.38).next_to(title, DOWN, buff=0.55)
        if rows.width > 13.2:
            rows.scale_to_fit_width(13.2)
        lines = [
            "On the small classics, all fourteen are solved, and PolyQN reaches the reported optima where SLSQP "
            "stops at a worse one.",
            "On the panels, the number of evaluations does not grow with the size, up to forty thousand variables.",
            "On a hundred and twenty-nine CUTEst problems, it is the most robust on evaluations, but on these small "
            "problems the Fortran of SLSQP is faster in wall time.",
            "Against IPOPT with a limited-memory Hessian, it needs one point three to four times fewer evaluations.",
            "On the L-bracket with local rules, lower volumes up to fifty by fifty, and a failure at eighty by eighty.",
            "With aggregation, at a hundred by a hundred, PolyQN uses fewer simulations, but MMA finds a lower "
            "volume.",
        ]
        for r, line in zip(rows, lines):
            self.narrate(line)
            self.play(FadeIn(r, shift=0.2 * RIGHT))
            self.hush()
        self.clear_all()


# --------------------------------------------------------------------------------------------- 13
class S13Recap(Narrated):
    def construct(self):
        pts = VGroup(
            text("1. curvature in the design space: an L-BFGS quadratic model", 26),
            text("2. the model minimised over the rules through its dual: only bounds, sparse products", 26),
            text("3. nonlinear rules as elastic rows, with a lid and a merit function", 26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        for p in pts:
            p.set_width(min(p.width, 12.8))
        self.narrate("Back to the wing box: forty thousand thicknesses, fourteen simulations, not one rule broken.")
        self.wait(1)
        self.hush()
        self.narrate("Three ideas made it possible.")
        self.wait(0.5)
        self.hush()
        for p, line in zip(pts, [
            "Curvature, learnt in the design space.",
            "A model minimised over the rules through its dual, which has only bounds and needs only sparse products.",
            "And nonlinear rules added as elastic rows, with a lid and a merit function.",
        ]):
            self.narrate(line)
            self.play(FadeIn(p, shift=0.2 * UP))
            self.hush()
        end = text("polyqn  ·  GEMSEO plugin  ·  LGPL v3", 26, GREY_B).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(end))
        self.wait(2)
        self.clear_all()


SCENES = ["S01Hook", "S02Difficulty", "S03Cases", "S04Others", "S05Box", "S06Model", "S07Dual",
          "S08Feasible", "S09Elastic", "S10Local", "S11Aggregation", "S12Evidence", "S13Recap"]
