"""Closed-loop DCM tracking with a physically limited ZMP, and push recovery.

The plan is only a reference. On a real robot the CoM state drifts or gets pushed,
and because the DCM is unstable, an error in it grows like e^{w t} unless the ZMP
is moved to push it back. The classic DCM tracking law (Englsberger et al.) is

    p_cmd = p_ref + (1 + k / w) (xi - xi_ref),

which turns the DCM error dynamics into  e_dot = -k e  as long as p_cmd is feasible.
The ZMP can only lie inside the support polygon, so p_cmd is projected onto it.
When the projection is active for too long the error escapes: without stepping
somewhere else, the robot falls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from .planner import Plan


def foot_corners(center, length, width) -> np.ndarray:
    hl, hw = length / 2, width / 2
    return np.array(center) + np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])


def support_polygon(plan: Plan, segment_index: int) -> np.ndarray:
    """Convex hull (counter-clockwise vertices) of all feet in contact during a segment."""
    p = plan.params
    feet = plan.segments[segment_index].support
    pts = np.vstack([foot_corners(plan.steps[k].pos, p.foot_length, p.foot_width) for k in feet])
    return pts[ConvexHull(pts).vertices]


def project_to_polygon(q: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Closest point of a convex polygon (CCW vertices) to q."""
    edges = np.roll(poly, -1, axis=0) - poly
    rel = q - poly
    inside = np.all(edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0] >= 0)
    if inside:
        return q
    s = np.clip(np.einsum("ij,ij->i", rel, edges) / np.einsum("ij,ij->i", edges, edges), 0, 1)
    cand = poly + s[:, None] * edges
    return cand[np.argmin(np.linalg.norm(cand - q, axis=1))]


@dataclass
class Push:
    time: float                 # [s]
    dv: tuple                   # instantaneous change of CoM velocity [m/s], e.g. (0, 0.3)


@dataclass
class ClosedLoop:
    t: np.ndarray
    com: np.ndarray
    vel: np.ndarray
    dcm: np.ndarray
    zmp: np.ndarray
    dcm_ref: np.ndarray
    saturated: np.ndarray       # True where the ZMP command was clipped
    fell: bool
    t_fall: float | None


def track(plan: Plan, push: Push | None = None, k: float = 3.0, dt: float = 1e-3,
          fall_threshold: float = 0.25) -> ClosedLoop:
    """Simulate the LIPM tracking the plan; integrate c_ddot = w^2 (c - p) with RK4.

    The robot is declared fallen when the DCM error exceeds ``fall_threshold`` metres.
    """
    w = plan.params.omega
    ref = plan.sample(dt)
    polys = [support_polygon(plan, i) for i in range(len(plan.segments))]
    gain = 1.0 + k / w

    n = ref["t"].size
    C, V, X, Z = (np.zeros((n, 2)) for _ in range(4))
    S = np.zeros(n, bool)
    c, v = plan.c0.copy(), plan.cd0.copy()
    pushed, fell, t_fall = push is None, False, None
    for i in range(n):
        t = ref["t"][i]
        if not pushed and t >= push.time:
            v = v + np.asarray(push.dv, float)
            pushed = True
        xi = c + v / w
        cmd = ref["zmp"][i] + gain * (xi - ref["dcm"][i])
        z = project_to_polygon(cmd, polys[ref["segment"][i]])
        C[i], V[i], X[i], Z[i], S[i] = c, v, xi, z, not np.allclose(z, cmd)
        if np.linalg.norm(xi - ref["dcm"][i]) > fall_threshold:
            fell, t_fall = True, t
            sl = slice(0, i + 1)
            return ClosedLoop(ref["t"][sl], C[sl], V[sl], X[sl], Z[sl], ref["dcm"][sl], S[sl], fell, t_fall)
        # RK4 on (c, v) with the ZMP held over the step
        def f(cc, vv):
            return vv, w**2 * (cc - z)
        k1c, k1v = f(c, v)
        k2c, k2v = f(c + dt / 2 * k1c, v + dt / 2 * k1v)
        k3c, k3v = f(c + dt / 2 * k2c, v + dt / 2 * k2v)
        k4c, k4v = f(c + dt * k3c, v + dt * k3v)
        c = c + dt / 6 * (k1c + 2 * k2c + 2 * k3c + k4c)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return ClosedLoop(ref["t"], C, V, X, Z, ref["dcm"], S, fell, t_fall)


def max_recoverable_push(plan: Plan, time: float, direction=(0.0, 1.0), k: float = 3.0,
                         hi: float = 2.0, tol: float = 5e-3, dt: float = 2e-3) -> float:
    """Largest velocity kick [m/s] in ``direction`` at ``time`` that the robot survives (bisection)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    lo = 0.0
    if not track(plan, Push(time, tuple(hi * d)), k=k, dt=dt).fell:
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if track(plan, Push(time, tuple(mid * d)), k=k, dt=dt).fell:
            hi = mid
        else:
            lo = mid
    return lo
