"""Figures and animations."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .control import ClosedLoop, Push, foot_corners, max_recoverable_push, track
from .planner import Plan

COM, DCM, ZMP, GREY, INK = "#2563eb", "#16a34a", "#dc2626", "#9ca3af", "#111827"
FOOT = {"L": "#93c5fd", "R": "#fdba74"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def _feet_2d(ax, plan: Plan, alpha=0.55):
    p = plan.params
    patches = []
    for f in plan.steps:
        poly = Polygon(foot_corners(f.pos, p.foot_length, p.foot_width), closed=True,
                       facecolor=FOOT[f.side], edgecolor=INK, lw=0.6, alpha=alpha, zorder=1)
        ax.add_patch(poly)
        patches.append(poly)
    return patches


def _active_feet(plan: Plan, seg_index: int, t: float):
    """Footprints already placed (index <= latest support) and the ones in contact."""
    support = plan.segments[seg_index].support
    return max(support), set(support)


# ----------------------------------------------------------------------------- animations
def animate_walk(plan: Plan, path: str, fps: int = 20, dt: float = 0.005) -> None:
    """3D inverted-pendulum view next to a top view of footprints, ZMP, DCM and CoM."""
    p = plan.params
    s = plan.sample(dt)
    idx = np.arange(0, s["t"].size, max(1, int(round(1 / (fps * dt)))))
    zc = p.com_height

    fig = plt.figure(figsize=(10, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1], hspace=0.12)
    ax3 = fig.add_subplot(gs[0], projection="3d")
    ax2 = fig.add_subplot(gs[1])

    # 3D scene
    feet3d = []
    for f in plan.steps:
        poly = Poly3DCollection([[(*c, 0.0) for c in foot_corners(f.pos, p.foot_length, p.foot_width)]],
                                facecolor=FOOT[f.side], edgecolor=INK, lw=0.5)
        ax3.add_collection3d(poly); feet3d.append(poly)
    path3, = ax3.plot([], [], [], color=GREY, lw=0.8, ls="--")
    trail3, = ax3.plot([], [], [], color=COM, lw=1.6)
    leg, = ax3.plot([], [], [], color=INK, lw=2.5)
    leg2, = ax3.plot([], [], [], color=INK, lw=2.5, alpha=0.35)
    mass, = ax3.plot([], [], [], "o", color=COM, ms=13)
    shadow, = ax3.plot([], [], [], "o", color=DCM, ms=6)
    zmp3, = ax3.plot([], [], [], "x", color=ZMP, ms=9, mew=2.5)
    x_mid = s["com"][:, 0].mean()
    ax3.set_ylim(-0.45, 0.45); ax3.set_zlim(0, 0.95)
    ax3.set_box_aspect((1.6, 0.9, 0.95), zoom=1.3); ax3.view_init(elev=14, azim=-66)
    ax3.set_yticks([-0.3, 0, 0.3]); ax3.set_zticks([0, 0.4, 0.8])
    ax3.set_xlabel("x [m]", labelpad=6); ax3.set_ylabel("y [m]", labelpad=2); ax3.set_zlabel("z [m]", labelpad=2)
    ax3.set_title("Linear inverted pendulum walking (camera follows the CoM)", fontsize=11, y=0.98)

    # top view
    feet2d = _feet_2d(ax2, plan)
    ax2.plot(s["zmp"][:, 0], s["zmp"][:, 1], color=ZMP, lw=0.8, alpha=0.25)
    ax2.plot(s["dcm"][:, 0], s["dcm"][:, 1], color=DCM, lw=0.8, alpha=0.25)
    ax2.plot(s["com"][:, 0], s["com"][:, 1], color=COM, lw=0.8, alpha=0.25)
    tz, = ax2.plot([], [], color=ZMP, lw=1.6, label="ZMP")
    td, = ax2.plot([], [], color=DCM, lw=1.6, label="DCM (capture point)")
    tc, = ax2.plot([], [], color=COM, lw=2.0, label="CoM")
    dz, = ax2.plot([], [], "x", color=ZMP, ms=9, mew=2.5)
    dd, = ax2.plot([], [], "o", color=DCM, ms=6)
    dc, = ax2.plot([], [], "o", color=COM, ms=9)
    label = ax2.text(0.01, 0.97, "", transform=ax2.transAxes, va="top", family="monospace", fontsize=8.5)
    ax2.set_aspect("equal"); ax2.set_xlim(-0.25, s["com"][:, 0].max() + 0.25); ax2.set_ylim(-0.32, 0.32)
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]"); ax2.set_title("Top view", fontsize=11, pad=4)
    ax2.legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    _style(ax2)
    fig.subplots_adjust(left=0.07, right=0.98, top=1.0, bottom=0.08)

    def frame(j):
        i = idx[j]
        seg = s["segment"][i]
        placed, contact = _active_feet(plan, seg, s["t"][i])
        c, z = s["com"][i], s["zmp"][i]
        feet = sorted(contact)
        f0 = plan.steps[feet[-1]].pos
        leg.set_data_3d([f0[0], c[0]], [f0[1], c[1]], [0, zc])
        if len(feet) == 2:
            f1 = plan.steps[feet[0]].pos
            leg2.set_data_3d([f1[0], c[0]], [f1[1], c[1]], [0, zc])
        else:
            leg2.set_data_3d([], [], [])
        mass.set_data_3d([c[0]], [c[1]], [zc])
        ax3.set_xlim(c[0] - 0.8, c[0] + 0.8)
        vis = np.abs(s["com"][:, 0] - c[0]) < 0.78
        path3.set_data_3d(s["com"][vis, 0], s["com"][vis, 1], np.full(vis.sum(), zc))
        past = vis & (np.arange(len(vis)) <= i)
        trail3.set_data_3d(s["com"][past, 0], s["com"][past, 1], np.full(past.sum(), zc))
        for f, a in zip(plan.steps, feet3d):
            a.set_visible(abs(f.pos[0] - c[0]) < 0.69)
        shadow.set_data_3d([s["dcm"][i, 0]], [s["dcm"][i, 1]], [0])
        zmp3.set_data_3d([z[0]], [z[1]], [0])
        for k, (a, b) in enumerate(zip(feet3d, feet2d)):
            al = 0.95 if k in contact else (0.35 if k <= placed else 0.08)
            a.set_alpha(al); b.set_alpha(al)
        sl = slice(0, i + 1)
        tz.set_data(s["zmp"][sl, 0], s["zmp"][sl, 1])
        td.set_data(s["dcm"][sl, 0], s["dcm"][sl, 1])
        tc.set_data(s["com"][sl, 0], s["com"][sl, 1])
        dz.set_data([z[0]], [z[1]]); dd.set_data([s["dcm"][i, 0]], [s["dcm"][i, 1]]); dc.set_data([c[0]], [c[1]])
        phase = {"SS": "single support", "DS": "double support", "stand": "standing"}[plan.segments[seg].kind]
        label.set_text(f"t = {s['t'][i]:4.2f} s   {phase}")
        return []

    FuncAnimation(fig, frame, frames=len(idx)).save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)


def animate_push(plan: Plan, push: Push, path: str, fps: int = 20, window=(1.6, 4.2), slow: float = 0.5) -> None:
    """Top view around a push: the ZMP slides to the edge of the foot to catch the DCM."""
    p = plan.params
    r = track(plan, push)
    ref = plan.sample(1e-3)
    n = r.t.size
    t_frames = np.arange(window[0], min(window[1], r.t[-1]), slow / fps)
    idx = np.clip(np.searchsorted(r.t, t_frames), 0, n - 1)
    err = np.linalg.norm(r.dcm - r.dcm_ref, axis=1)

    fig, (ax, ae) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    feet = _feet_2d(ax, plan, alpha=0.35)
    ax.plot(ref["dcm"][:, 0], ref["dcm"][:, 1], color=DCM, ls="--", lw=1, alpha=0.6, label="planned DCM")
    tc, = ax.plot([], [], color=COM, lw=2, label="CoM")
    td, = ax.plot([], [], color=DCM, lw=1.6, label="DCM")
    tz, = ax.plot([], [], color=ZMP, lw=1.2, label="ZMP (feasible)")
    dz, = ax.plot([], [], "x", color=ZMP, ms=10, mew=2.5)
    dc, = ax.plot([], [], "o", color=COM, ms=9)
    dd, = ax.plot([], [], "o", color=DCM, ms=6)
    i_push = np.searchsorted(r.t, push.time)
    c_push = r.com[i_push]
    dv = np.asarray(push.dv); scale = 0.35 / max(np.linalg.norm(dv), 1e-9)
    arrow = ax.annotate("", xy=c_push, xytext=c_push - dv * scale,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5))
    arrow.set_visible(False)
    label = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9)
    xs = r.com[(r.t > window[0]) & (r.t < window[1]), 0]
    ax.set_aspect("equal"); ax.set_xlim(xs.min() - 0.3, xs.max() + 0.4); ax.set_ylim(-0.45, 0.45)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title(f"Lateral push of {np.linalg.norm(dv):.2f} m/s during single support", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    _style(ax)

    ae.axvline(push.time, color=INK, lw=1, ls=":")
    ae.fill_between(r.t, 0, 1, where=r.saturated, color=ZMP, alpha=0.12, transform=ae.get_xaxis_transform(),
                    label="ZMP at foot edge")
    el, = ae.plot([], [], color=DCM, lw=1.8, label=r"$|\xi-\xi_{ref}|$")
    ae.set_xlim(*window); ae.set_ylim(0, max(err.max() * 1.15, 0.05))
    ae.set_xlabel("time [s]"); ae.set_ylabel("DCM error [m]"); ae.set_title("Recovery", fontsize=11)
    ae.legend(fontsize=8, frameon=False, loc="upper right")
    _style(ae)
    fig.tight_layout()

    def frame(j):
        i = idx[j]
        seg = plan._segment_index(np.array([r.t[i]]))[0]
        contact = set(plan.segments[seg].support)
        placed = max(contact)
        for k, f in enumerate(feet):
            f.set_alpha(0.9 if k in contact else (0.3 if k <= placed else 0.06))
        lo = max(0, np.searchsorted(r.t, window[0]))
        sl = slice(lo, i + 1)
        tc.set_data(r.com[sl, 0], r.com[sl, 1]); td.set_data(r.dcm[sl, 0], r.dcm[sl, 1])
        tz.set_data(r.zmp[sl, 0], r.zmp[sl, 1])
        dz.set_data([r.zmp[i, 0]], [r.zmp[i, 1]]); dc.set_data([r.com[i, 0]], [r.com[i, 1]])
        dd.set_data([r.dcm[i, 0]], [r.dcm[i, 1]])
        arrow.set_visible(push.time - 0.02 <= r.t[i] <= push.time + 0.35)
        el.set_data(r.t[lo:i + 1], err[lo:i + 1])
        state = "ZMP at foot edge" if r.saturated[i] else ""
        label.set_text(f"t = {r.t[i]:4.2f} s  {state}")
        return []

    FuncAnimation(fig, frame, frames=len(idx)).save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)


# ----------------------------------------------------------------------------- static figures
def plot_comparison(base: Plan, ds: Plan, path: str) -> dict:
    sb, sd = base.sample(0.002), ds.sample(0.002)
    fig = plt.figure(figsize=(13, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    for k, (pl, s, title) in enumerate([(base, sb, "(a) Single support only"),
                                        (ds, sd, "(b) With double support, start and stop at rest")]):
        ax = fig.add_subplot(gs[0, k])
        _feet_2d(ax, pl, alpha=0.45)
        ax.plot(s["zmp"][:, 0], s["zmp"][:, 1], color=ZMP, lw=1.2, label="ZMP")
        ax.plot(s["dcm"][:, 0], s["dcm"][:, 1], color=DCM, lw=1.2, label="DCM")
        ax.plot(s["com"][:, 0], s["com"][:, 1], color=COM, lw=2, label="CoM")
        ax.plot(*s["com"][0], "o", color=COM); ax.plot(*s["com"][-1], "s", color=COM)
        ax.set_aspect("equal"); ax.set_ylim(-0.3, 0.3); ax.set_title(title, fontsize=11)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); _style(ax)
        if k == 0:
            ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(sb["t"], sb["vel"][:, 1], color=GREY, label="single support only")
    ax.plot(sd["t"], sd["vel"][:, 1], color=COM, label="with double support")
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"lateral CoM velocity $\dot c_y$ [m/s]")
    ax.set_title("(c) Lateral velocity: the single-support plan must start already moving", fontsize=11)
    ax.legend(fontsize=8, frameon=False); _style(ax)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(sb["t"], sb["acc"][:, 1], color=GREY, label="single support only")
    ax.plot(sd["t"], sd["acc"][:, 1], color=COM, label="with double support")
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"lateral CoM acceleration $\ddot c_y$ [m/s$^2$]")
    ax.set_title("(d) Lateral acceleration: jumps vs. continuous", fontsize=11)
    ax.legend(fontsize=8, frameon=False); _style(ax)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

    def jump(s):
        return float(np.abs(np.diff(s["acc"], axis=0)).max())
    return {"baseline_initial_velocity": base.cd0.tolist(), "ds_initial_velocity": ds.cd0.tolist(),
            "baseline_final_com": sb["com"][-1].tolist(), "ds_final_com": sd["com"][-1].tolist(),
            "baseline_max_acc_jump_per_2ms": jump(sb), "ds_max_acc_jump_per_2ms": jump(sd),
            "baseline_peak_lat_acc": float(np.abs(sb["acc"][:, 1]).max()),
            "ds_peak_lat_acc": float(np.abs(sd["acc"][:, 1]).max())}


def plot_timeseries(plan: Plan, path: str) -> None:
    s = plan.sample(0.002)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for a, k, name in ((axes[0], 0, "forward x"), (axes[1], 1, "lateral y")):
        for seg in plan.segments:
            if seg.kind == "DS":
                a.axvspan(seg.t0, seg.t0 + seg.T, color=GREY, alpha=0.15, lw=0)
        a.plot(s["t"], s["zmp"][:, k], color=ZMP, lw=1.4, label="ZMP")
        a.plot(s["t"], s["dcm"][:, k], color=DCM, lw=1.4, label="DCM")
        a.plot(s["t"], s["com"][:, k], color=COM, lw=2, label="CoM")
        a.set_ylabel(f"{name} [m]"); _style(a)
    axes[0].legend(fontsize=8, frameon=False, ncol=3)
    axes[0].set_title("Plan over time (grey bands: double support)", fontsize=11)
    axes[1].set_xlabel("time [s]")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_push_study(plan: Plan, path: str, seg_index: int = 4, n_times: int = 14) -> dict:
    """(a) DCM error after three pushes; (b) largest survivable push over one step cycle."""
    ss, ds = plan.segments[seg_index], plan.segments[seg_index + 1]
    t_push = ss.t0 + 0.3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    cols = ["#16a34a", "#ca8a04", "#dc2626"]
    outward = np.sign(plan.steps[ss.support[0]].pos[1]) or 1.0
    results = {}
    for dv, c in zip((0.10, 0.20, 0.30), cols):
        r = track(plan, Push(t_push, (0.0, outward * dv)))
        e = np.linalg.norm(r.dcm - r.dcm_ref, axis=1)
        lab = f"{dv:.2f} m/s – " + ("falls" if r.fell else "recovers")
        ax.plot(r.t, e, color=c, lw=1.6, label=lab)
        results[f"push_{dv:.2f}"] = "falls" if r.fell else "recovers"
    ax.axvline(t_push, color=INK, ls=":", lw=1)
    ax.set_xlim(t_push - 0.2, t_push + 2.2); ax.set_ylim(0, 0.27)
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"DCM error $|\xi-\xi_{ref}|$ [m]")
    ax.set_title("(a) Outward lateral push during single support", fontsize=11)
    ax.legend(fontsize=8, frameon=False); _style(ax)

    ax = axes[1]
    times = np.linspace(ss.t0 + 0.02, ds.t0 + ds.T - 0.02, n_times)
    dirs = {"forward": (1, 0), "backward": (-1, 0), "outward": (0, outward), "inward": (0, -outward)}
    map_ = {}
    for (name, d), c in zip(dirs.items(), ("#2563eb", "#7c3aed", "#dc2626", "#ea580c")):
        vals = [max_recoverable_push(plan, t, d) for t in times]
        map_[name] = vals
        ax.plot((times - ss.t0) / plan.params.t_step * 100, vals, "o-", ms=3, color=c, label=name)
    ax.axvspan((ds.t0 - ss.t0) / plan.params.t_step * 100, 100, color=GREY, alpha=0.15, lw=0)
    ax.text(((ds.t0 - ss.t0) / plan.params.t_step * 100 + 100) / 2, 0.02, "double\nsupport",
            ha="center", fontsize=8)
    ax.set_xlabel("push instant [% of step]"); ax.set_ylabel("largest recoverable push [m/s]")
    ax.set_title("(b) Robustness over one step, ankle strategy only (no step adjustment)", fontsize=11)
    ax.legend(fontsize=8, frameon=False, ncol=2); ax.set_ylim(bottom=0); _style(ax)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    results["recoverable_push_map"] = {"phase_percent": ((times - ss.t0) / plan.params.t_step * 100).tolist(),
                                       **map_}
    return results
