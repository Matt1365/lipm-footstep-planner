import numpy as np
import pytest

from lipm_planner import WalkParams, baseline_plan, double_support_plan, footstep_plan, rk4_com
from lipm_planner.control import Push, project_to_polygon, support_polygon, track

P = WalkParams()
BASE, DS = baseline_plan(P), double_support_plan(P)


def test_footstep_plan_alternates_and_closes():
    steps = footstep_plan(P)
    assert len(steps) == P.n_steps + 2
    sides = [s.side for s in steps]
    assert all(a != b for a, b in zip(sides, sides[1:]))
    assert steps[-1].pos[0] == pytest.approx(steps[-2].pos[0])           # feet side by side at the end
    assert abs(steps[-1].pos[1] - steps[-2].pos[1]) == pytest.approx(P.step_width)
    np.testing.assert_allclose(np.diff([s.pos[0] for s in steps[1:-1]]), P.step_length)


@pytest.mark.parametrize("plan", [BASE, DS], ids=["baseline", "double-support"])
def test_closed_form_satisfies_lipm(plan):
    s = plan.sample(0.002)
    w = P.omega
    assert np.abs(s["acc"] - w**2 * (s["com"] - s["zmp"])).max() < 1e-10
    assert np.abs(s["dcm"] - (s["com"] + s["vel"] / w)).max() < 1e-12


@pytest.mark.parametrize("plan", [BASE, DS], ids=["baseline", "double-support"])
def test_rk4_agrees_with_closed_form(plan):
    s = plan.sample(0.005)
    assert np.abs(rk4_com(plan, 0.005) - s["com"]).max() < 1e-8


def test_double_support_plan_starts_and_stops_at_rest_between_the_feet():
    s = DS.sample(0.005)
    assert np.allclose(DS.cd0, 0)
    np.testing.assert_allclose(s["com"][0], [0, 0], atol=3e-3)
    mid_end = 0.5 * (DS.steps[-1].pos + DS.steps[-2].pos)
    np.testing.assert_allclose(s["com"][-1], mid_end, atol=3e-3)
    assert np.linalg.norm(s["vel"][-1]) < 0.01


def test_baseline_needs_an_initial_push_and_ends_over_one_foot():
    assert abs(BASE.cd0[1]) > 0.2
    assert abs(BASE.sample(0.005)["com"][-1, 1]) > 0.08


def test_double_support_makes_acceleration_continuous():
    jump = lambda pl: np.abs(np.diff(pl.sample(0.002)["acc"], axis=0)).max()
    assert jump(DS) < 0.05 < 1.0 < jump(BASE)


def test_planned_zmp_stays_in_the_support_polygon():
    s = DS.sample(0.005)
    for z, seg in zip(s["zmp"], s["segment"]):
        poly = support_polygon(DS, seg)
        np.testing.assert_allclose(project_to_polygon(z, poly), z, atol=1e-12)


def test_projection_onto_polygon():
    sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)             # counter-clockwise
    np.testing.assert_allclose(project_to_polygon(np.array([0.2, 0.3]), sq), [0.2, 0.3])
    np.testing.assert_allclose(project_to_polygon(np.array([3.0, 0.5]), sq), [1.0, 0.5])
    np.testing.assert_allclose(project_to_polygon(np.array([2.0, 2.0]), sq), [1.0, 1.0])


def test_tracking_nominal_and_pushes():
    assert not track(DS).fell
    t_push = DS.segments[4].t0 + 0.3
    assert not track(DS, Push(t_push, (0.0, -0.10))).fell
    assert track(DS, Push(t_push, (0.0, -0.40))).fell
