"""Waypoint-height play oracles for the R3 bias source (PLAN_2026-12-07.md W5c, R3; user 12-10).

The gain-5 reference pool showed that switching to OGBench's markov oracles, not the gain, makes the G-bias gap, so this
variant stays in the play family: OGBench's plan oracles (cube, button, drawer, window) with every approach waypoint
raised. PlanOracle.above(pose, z) places a keyframe z metres above a pose; the variant adds --shift (fixed at 0.1 m before
any data, user-approved 12-10) to every call with z > 0 and leaves z <= 0 (the button press itself) unchanged:
  cube    pick / place approach 0.1 + U(0, 0.1)  ->  0.2 + U(0, 0.1)
  button  press start 0.06                       ->  0.16
  drawer  approach / clearance 0.12              ->  0.22
  window  approach / clearance 0.06              ->  0.16
Everything else (keyframe times, plan noise 0.1, smoothing 0.5, the per-step controller, the random draws and their
order) is OGBench's code unchanged. experiments/w5c/check_wp_oracles.py verifies that shift 0 reproduces OGBench's plans
exactly and that shift 0.1 moves only the approach waypoints.

make_agents(env, env_name, shift) builds the per-task oracle dict as OGBench's generate_manipspace.py does for 'play'.
"""
from ogbench.manipspace.oracles.plan.button_plan import ButtonPlanOracle
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
from ogbench.manipspace.oracles.plan.drawer_plan import DrawerPlanOracle
from ogbench.manipspace.oracles.plan.window_plan import WindowPlanOracle


def with_shift(cls):
    def __init__(self, *args, shift=0.0, **kwargs):
        cls.__init__(self, *args, **kwargs)
        self._wp_shift = float(shift)

    def above(self, pose, z):
        return cls.above(self, pose, z + self._wp_shift if z > 0 else z)

    return type(f'Wp{cls.__name__}', (cls,), {
        '__init__': __init__, 'above': above, '__module__': __name__,
        '__doc__': f'{cls.__name__} with every approach waypoint (above(pose, z), z > 0) raised by shift metres.'})


WpCubePlanOracle = with_shift(CubePlanOracle)
WpButtonPlanOracle = with_shift(ButtonPlanOracle)
WpDrawerPlanOracle = with_shift(DrawerPlanOracle)
WpWindowPlanOracle = with_shift(WindowPlanOracle)


def make_agents(env, env_name, shift=0.0, noise=0.1, noise_smoothing=0.5):
    """Per-task plan oracles as generate_manipspace.py builds them for play data, with the waypoint shift."""
    kw = dict(env=env, noise=noise, noise_smoothing=noise_smoothing, shift=shift)
    if 'cube' in env_name:
        return {'cube': WpCubePlanOracle(**kw)}
    if 'scene' in env_name:
        return {'cube': WpCubePlanOracle(**kw), 'button': WpButtonPlanOracle(**kw),
                'drawer': WpDrawerPlanOracle(**kw), 'window': WpWindowPlanOracle(**kw)}
    raise ValueError(f'no plan oracles for {env_name}')
