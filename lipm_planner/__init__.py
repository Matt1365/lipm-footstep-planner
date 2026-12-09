"""Footstep and centre-of-mass planning for bipedal walking with the Linear Inverted Pendulum Model."""

from .planner import (Footstep, Plan, Segment, WalkParams, baseline_plan,
                      double_support_plan, footstep_plan, rk4_com)

__all__ = ["Footstep", "Plan", "Segment", "WalkParams", "baseline_plan",
           "double_support_plan", "footstep_plan", "rk4_com"]
__version__ = "1.0.0"
