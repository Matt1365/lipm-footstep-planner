# LIPM Footstep Planner – Capture-Point Walking and Push Recovery

![tests](https://github.com/Matt1365/lipm-footstep-planner/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Project type:** motion planning and control study · bipedal / humanoid locomotion · Linear Inverted Pendulum Model · Divergent Component of Motion (capture point) · numerical verification

![Planned walk: inverted pendulum in 3D and top view of footprints, ZMP, DCM and CoM](media/lipm_walking.gif)

How does a humanoid robot decide where its body should be at every instant so that it walks
without tipping over? This project plans a straight walk for a bipedal robot with the **Linear
Inverted Pendulum Model (LIPM)**: footstep plan → ZMP plan → **DCM / capture-point plan by backward
recursion** → centre-of-mass trajectory. Everything is solved **in closed form**, checked against an
independent RK4 integration, and then put under stress: the plan is tracked by a feedback controller
with a physically limited ZMP while the robot is **pushed**.

![Push recovery: the ZMP moves to the edge of the foot to catch the diverging DCM](media/push_recovery.gif)

## Problem

Plan and verify a straight walk for a bipedal robot:

| Parameter | Value |
| --- | --- |
| steps | 8 (the last one closes the feet side by side) |
| step length / step width | 0.30 m / 0.20 m |
| CoM height z_c | 0.80 m |
| step duration | 0.80 s (0.60 s single support + 0.20 s double support) |
| foot size | 0.22 m × 0.10 m |
| standing phase before and after walking | 1.0 s |

Requirements: the ZMP must stay inside the feet in contact; the robot should **start and stop at rest
with its CoM between the feet**; the CoM trajectory must satisfy the LIPM equations exactly.

## Model

**LIPM.** All mass in the CoM at constant height z_c, massless legs, no angular momentum about the CoM.
The horizontal dynamics are linear in the ZMP p:

$$\ddot{\mathbf c} = \omega^2(\mathbf c - \mathbf p), \qquad \omega = \sqrt{g/z_c} = 3.50\ \mathrm{s^{-1}}$$

**Divergent Component of Motion (DCM, = instantaneous capture point).** With
$\boldsymbol\xi = \mathbf c + \dot{\mathbf c}/\omega$ the second-order system splits into

$$\dot{\boldsymbol\xi} = \omega(\boldsymbol\xi - \mathbf p) \quad\text{(unstable)}, \qquad
\dot{\mathbf c} = -\omega(\mathbf c - \boldsymbol\xi) \quad\text{(stable)}.$$

The CoM simply follows the DCM; only the DCM has to be planned, and because it is unstable forward in
time it is planned **backwards** from the final rest position.

**Piecewise-linear ZMP.** The ZMP is constant on the stance foot during single support and moves
linearly from foot to foot during double support. On a segment with
$\mathbf p(\tau) = \mathbf p_0 + \mathbf v\tau$ the DCM has the closed form

$$\boldsymbol\xi(\tau) = \mathbf p_0 + \mathbf v\tau + \frac{\mathbf v}{\omega} + \mathbf K e^{\omega\tau},
\qquad \mathbf K = e^{-\omega T}\Big(\boldsymbol\xi(T) - \mathbf p(T) - \frac{\mathbf v}{\omega}\Big),$$

which gives the backward recursion from segment end to segment start. The CoM follows analytically as
$\mathbf c(\tau) = \mathbf p_0 + \mathbf v\tau + \tfrac{\mathbf K}{2}e^{\omega\tau} + \mathbf H e^{-\omega\tau}$.

**Plan sequence.** stand (ZMP between the feet) → shift weight to the first stance foot → 8 × [single
support → weight transfer] → shift back between the final feet → stand.

## Results

### 1. Why double support and a standing phase matter

![Comparison of a single-support-only plan and the full plan](media/plan_comparison.png)

A textbook plan that only jumps the ZMP from footprint to footprint (a) works on paper but has
three physical problems that the full plan (b) removes:

| | single support only | with double support, start/stop at rest |
| --- | --- | --- |
| initial CoM velocity | **0.31 m/s sideways** – the robot would have to be moving already | **0** |
| final CoM position | over one foot (y = 0.094 m) | between the feet (y = −0.001 m) |
| CoM acceleration | **jumps** at every footfall (3.7 m/s² within 2 ms) | continuous (≤ 0.03 m/s² per 2 ms) |
| peak lateral acceleration | 1.29 m/s² | 0.96 m/s² |

### 2. The plan over time

![ZMP, DCM and CoM over time](media/timeseries.png)

The DCM always leads the CoM, and the ZMP stays "behind" the DCM: that is what keeps pushing the
body forward and side to side without ever leaving the feet.

### 3. Verification

| Check | Result |
| --- | --- |
| LIPM residual $\lVert\ddot{\mathbf c}-\omega^2(\mathbf c-\mathbf p)\rVert$ of the closed form | 3 × 10⁻¹⁵ m/s² |
| CoM from closed form vs. independent RK4 (dt = 5 ms) | 9 × 10⁻¹¹ m |
| planned ZMP inside the support polygon | at every sample |
| closed-loop tracking of the nominal plan, max DCM error | 0.4 mm |

### 4. Push recovery with a limited ZMP

The plan is tracked with the DCM controller
$\mathbf p_{cmd} = \mathbf p_{ref} + (1 + k/\omega)(\boldsymbol\xi - \boldsymbol\xi_{ref})$, $k = 3\ \mathrm{s^{-1}}$,
which makes the DCM error decay as $e^{-kt}$ – as long as the commanded ZMP lies inside the foot.
It is projected onto the support polygon; once it saturates for too long the unstable DCM escapes.

![Push recovery study](media/push_recovery.png)

(a) Outward pushes in the middle of single support: 0.10 m/s and 0.20 m/s are absorbed (the larger one
with the ZMP pinned to the foot edge for a while), 0.30 m/s is not. (b) Largest survivable push over
one step: **0.18–0.29 m/s sideways** and **0.41–0.58 m/s forward/backward** – the long foot helps
in x, the narrow foot limits y. Robustness is highest at the start of double support, when the
support polygon spans both feet.

## Run it

```bash
pip install -r requirements.txt
python scripts/make_figures.py          # all figures, both GIFs and results/summary.json (~2 min)
python scripts/make_figures.py --fast   # figures without animations and push map
pytest                                  # 11 tests
```

```python
from lipm_planner import WalkParams, double_support_plan
from lipm_planner.control import Push, track

plan = double_support_plan(WalkParams(n_steps=12, step_length=0.25, t_step=0.7))
traj = plan.sample(dt=0.005)            # dict: t, zmp, dcm, com, vel, acc
result = track(plan, Push(time=3.0, dv=(0.0, 0.15)))
print(result.fell)
```

## Repository layout

```
lipm_planner/
  planner.py    footstep plan, ZMP segments, backward DCM recursion, closed-form CoM, RK4 check
  control.py    support polygons, ZMP projection, DCM tracking with pushes, push-limit search
  plotting.py   figures and the two animations
scripts/        make_figures.py
tests/          planning, physics, feasibility and control tests
media/          animations and figures
results/        summary.json with every number quoted above
```

## Limitations and next steps

* Flat ground, constant CoM height, massless legs: no swing-leg dynamics, no angular momentum,
  and the only actuation limit is that the ZMP stays inside the feet.
* Push recovery uses only the ZMP ("ankle strategy"). Larger pushes need **step adjustment** – moving
  the next footstep towards the capture point – which is the natural extension of this planner.
* Next: footstep adaptation, turning and variable step timing, and model-predictive control of the ZMP.

## Background reading

* S. Kajita et al., "The 3D Linear Inverted Pendulum Mode: A simple modeling for a biped walking
  pattern generation", IROS 2001.
* J. Pratt et al., "Capture Point: A Step toward Humanoid Push Recovery", Humanoids 2006.
* J. Englsberger, C. Ott, A. Albu-Schäffer, "Three-Dimensional Bipedal Walking Control Based on
  Divergent Component of Motion", IEEE Transactions on Robotics, 2015.

## Licence

MIT © Mahdi Asqarian
