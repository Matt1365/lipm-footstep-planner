"""Regenerate every figure, both animations and results/summary.json.

    python scripts/make_figures.py            # everything
    python scripts/make_figures.py --fast     # skip animations and the push map
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lipm_planner import WalkParams, baseline_plan, double_support_plan, rk4_com   # noqa: E402
from lipm_planner.control import Push, track                                        # noqa: E402
from lipm_planner.plotting import (animate_push, animate_walk, plot_comparison,     # noqa: E402
                                   plot_push_study, plot_timeseries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    media, results = ROOT / "media", ROOT / "results"
    media.mkdir(exist_ok=True); results.mkdir(exist_ok=True)

    p = WalkParams()
    base, ds = baseline_plan(p), double_support_plan(p)
    s = ds.sample(0.005)
    w = p.omega

    summary = {
        "omega_1_per_s": w,
        "duration_s": ds.duration,
        "distance_m": float(ds.steps[-1].pos[0]),
        "average_speed_m_s": float(ds.steps[-1].pos[0] / (ds.duration - 2 * p.t_stand)),
        "lipm_residual_max": float(np.abs(s["acc"] - w**2 * (s["com"] - s["zmp"])).max()),
        "rk4_vs_closed_form_max_m": float(np.abs(rk4_com(ds, 0.005) - s["com"]).max()),
        "nominal_tracking_max_dcm_error_m": float(
            np.abs(track(ds).dcm - track(ds).dcm_ref).max()),
    }
    summary.update(plot_comparison(base, ds, media / "plan_comparison.png"))
    plot_timeseries(ds, media / "timeseries.png")
    if not args.fast:
        summary.update(plot_push_study(ds, media / "push_recovery.png"))
        animate_walk(ds, media / "lipm_walking.gif")
        ss = ds.segments[4]
        outward = np.sign(ds.steps[ss.support[0]].pos[1])
        animate_push(ds, Push(ss.t0 + 0.3, (0.0, 0.18 * outward)), media / "push_recovery.gif")

    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "recoverable_push_map"}, indent=2))


if __name__ == "__main__":
    main()
