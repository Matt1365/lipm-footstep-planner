"""Footstep, ZMP, DCM and CoM planning for the Linear Inverted Pendulum Model (LIPM).

LIPM: the robot is a point mass at constant height z_c above flat ground,
supported by massless legs. The horizontal CoM dynamics are linear,

    c_ddot = w^2 (c - p),          w = sqrt(g / z_c),

where p is the Zero Moment Point (ZMP), which must stay inside the support
polygon. Splitting the state into the Divergent Component of Motion (DCM)

    xi = c + c_dot / w

gives one unstable and one stable first-order system:

    xi_dot = w (xi - p)       (unstable: must be planned backwards in time)
    c_dot  = -w (c - xi)      (stable: the CoM simply follows the DCM)

The ZMP reference here is piecewise *linear* in time (constant during single
support, linear transfer during double support), so the DCM and the CoM have
closed-form solutions on every segment. No numerical integration is needed for
the plan itself; RK4 is used only as an independent check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WalkParams:
    step_length: float = 0.3    # forward distance between consecutive footprints [m]
    step_width: float = 0.2     # lateral distance between left and right foot [m]
    n_steps: int = 8            # number of steps, the last one closes the feet side by side
    com_height: float = 0.8     # z_c [m]
    t_step: float = 0.8         # duration of one step = single + double support [s]
    t_ds: float = 0.2           # double-support (weight transfer) part of a step [s]
    t_stand: float = 1.0        # standing phase before the first and after the last step [s]
    foot_length: float = 0.22   # [m]
    foot_width: float = 0.10    # [m]
    g: float = 9.81

    @property
    def omega(self) -> float:
        return float(np.sqrt(self.g / self.com_height))

    @property
    def t_ss(self) -> float:
        return self.t_step - self.t_ds


@dataclass(frozen=True)
class Footstep:
    pos: np.ndarray     # (x, y) centre of the foot [m]
    side: str           # "L" or "R"


def footstep_plan(p: WalkParams, first_swing: str = "R") -> list[Footstep]:
    """Start with both feet side by side at x = 0, walk straight ahead, end side by side.

    Each of the first n_steps-1 steps places the swing foot one step_length ahead of the
    previous footprint; the last step brings the trailing foot next to the leading one.
    """
    if p.n_steps < 2:
        raise ValueError("need at least two steps")
    y = {"L": p.step_width / 2, "R": -p.step_width / 2}
    other = {"L": "R", "R": "L"}
    swing = first_swing
    plan = [Footstep(np.array([0.0, y[swing]]), swing),
            Footstep(np.array([0.0, y[other[swing]]]), other[swing])]
    for k in range(1, p.n_steps):
        plan.append(Footstep(np.array([round(k * p.step_length, 12), y[swing]]), swing))
        swing = other[swing]
    last_x = round((p.n_steps - 1) * p.step_length, 12)
    plan.append(Footstep(np.array([last_x, y[swing]]), swing))
    return plan


@dataclass
class Segment:
    t0: float           # start time [s]
    T: float            # duration [s]
    p0: np.ndarray      # ZMP at start [m]
    p1: np.ndarray      # ZMP at end [m]
    support: tuple      # indices of footprints in contact
    kind: str           # "stand", "SS" or "DS"

    @property
    def v(self) -> np.ndarray:
        return (self.p1 - self.p0) / self.T


@dataclass
class Plan:
    params: WalkParams
    steps: list[Footstep]
    segments: list[Segment]
    xi_end: np.ndarray = field(default=None)    # DCM at the end of every segment
    c0: np.ndarray = field(default=None)        # initial CoM
    cd0: np.ndarray = field(default=None)       # initial CoM velocity
    name: str = ""

    @property
    def duration(self) -> float:
        s = self.segments[-1]
        return s.t0 + s.T

    # --- planning -----------------------------------------------------
    def solve(self, c0=None, at_rest: bool = False) -> "Plan":
        """Backward DCM recursion, then pick the initial CoM state.

        at_rest=True starts with c_dot = 0 (c0 = xi(0)); otherwise c0 is given and
        the initial velocity is chosen as w (xi(0) - c0), as a pure single-support plan requires.
        """
        w = self.params.omega
        xi = [None] * len(self.segments)
        nxt = self.segments[-1].p1.astype(float)                  # come to rest over the final ZMP
        for i in range(len(self.segments) - 1, -1, -1):
            xi[i] = nxt
            s = self.segments[i]
            nxt = s.p0 + s.v / w + np.exp(-w * s.T) * (nxt - s.p1 - s.v / w)
        self.xi_end = np.array(xi)
        xi0 = nxt
        if at_rest:
            self.c0, self.cd0 = xi0.copy(), np.zeros(2)
        else:
            self.c0 = np.asarray(c0, float)
            self.cd0 = w * (xi0 - self.c0)
        return self

    # --- evaluation ---------------------------------------------------
    def _segment_index(self, t: np.ndarray) -> np.ndarray:
        starts = np.array([s.t0 for s in self.segments])
        return np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.segments) - 1)

    def sample(self, dt: float = 0.005) -> dict:
        """Closed-form ZMP, DCM, CoM position, velocity and acceleration on a time grid."""
        w = self.params.omega
        t = np.arange(0.0, self.duration + 1e-12, dt)
        out = {k: np.zeros((t.size, 2)) for k in ("zmp", "dcm", "com", "vel", "acc")}
        seg = self._segment_index(t)
        c = self.c0.copy()
        for i, s in enumerate(self.segments):
            K = np.exp(-w * s.T) * (self.xi_end[i] - s.p1 - s.v / w)   # xi = p0 + v tau + v/w + K e^{w tau}
            H = c - s.p0 - K / 2                                          # c  = p0 + v tau + K/2 e^{w tau} + H e^{-w tau}
            m = seg == i
            tau = (t[m] - s.t0)[:, None]
            ep, em = np.exp(w * tau), np.exp(-w * tau)
            out["zmp"][m] = s.p0 + s.v * tau
            out["dcm"][m] = s.p0 + s.v * tau + s.v / w + K * ep
            out["com"][m] = s.p0 + s.v * tau + K / 2 * ep + H * em
            out["vel"][m] = s.v + w * K / 2 * ep - w * H * em
            out["acc"][m] = w**2 * K / 2 * ep + w**2 * H * em
            e1, e2 = np.exp(w * s.T), np.exp(-w * s.T)
            c = s.p0 + s.v * s.T + K / 2 * e1 + H * e2
        out["t"], out["segment"] = t, seg
        return out


def _foot_mid(a: Footstep, b: Footstep) -> np.ndarray:
    return 0.5 * (a.pos + b.pos)


def baseline_plan(p: WalkParams, steps: list[Footstep] | None = None) -> Plan:
    """Textbook single-support plan: ZMP jumps from footprint to footprint, one step period each.

    The CoM starts between the feet but the DCM does not, so the plan needs an
    initial velocity; it ends with the CoM over the last footprint, not between the feet.
    """
    steps = footstep_plan(p) if steps is None else steps
    segs = [Segment(i * p.t_step, p.t_step, f.pos.copy(), f.pos.copy(), (i,), "SS")
            for i, f in enumerate(steps)]
    plan = Plan(p, steps, segs, name="single support only")
    return plan.solve(c0=_foot_mid(steps[0], steps[1]))


def double_support_plan(p: WalkParams, steps: list[Footstep] | None = None) -> Plan:
    """Plan that starts and ends at rest with the CoM between the feet.

    stand (ZMP between feet) -> transfer to first stance foot -> [single support -> transfer]*
    -> transfer back between the final feet -> stand.
    """
    steps = footstep_plan(p) if steps is None else steps
    segs, t = [], 0.0

    def add(T, p0, p1, support, kind):
        nonlocal t
        segs.append(Segment(t, T, np.asarray(p0, float), np.asarray(p1, float), support, kind))
        t += T

    mid0 = _foot_mid(steps[0], steps[1])
    add(p.t_stand, mid0, mid0, (0, 1), "stand")
    # the first footprint is the first swing foot; support starts on footprint 1
    add(p.t_ds, mid0, steps[1].pos, (0, 1), "DS")
    for k in range(1, len(steps) - 1):
        add(p.t_ss, steps[k].pos, steps[k].pos, (k,), "SS")
        if k < len(steps) - 2:
            add(p.t_ds, steps[k].pos, steps[k + 1].pos, (k, k + 1), "DS")
    mid1 = _foot_mid(steps[-2], steps[-1])
    add(p.t_ds, steps[-2].pos, mid1, (len(steps) - 2, len(steps) - 1), "DS")
    add(p.t_stand, mid1, mid1, (len(steps) - 2, len(steps) - 1), "stand")
    plan = Plan(p, steps, segs, name="double support, start and stop at rest")
    return plan.solve(at_rest=True)


def rk4_com(plan: Plan, dt: float = 0.005) -> np.ndarray:
    """Independent check: integrate c_dot = -w (c - xi_ref(t)) with RK4 on the same grid."""
    w = plan.params.omega
    fine = plan.sample(dt / 2)
    xi = fine["dcm"]
    n = (xi.shape[0] - 1) // 2
    c = plan.c0.copy()
    out = [c.copy()]
    for k in range(n):
        a, m, b = xi[2 * k], xi[2 * k + 1], xi[2 * k + 2]
        k1 = -w * (c - a)
        k2 = -w * (c + 0.5 * dt * k1 - m)
        k3 = -w * (c + 0.5 * dt * k2 - m)
        k4 = -w * (c + dt * k3 - b)
        c = c + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(c.copy())
    return np.array(out)
