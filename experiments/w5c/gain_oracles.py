"""Gain-shift markov oracles for the B (systematic bias) label source (PLAN_2026-12-07.md, W5c).

OGBench's markov oracles (cube, button, drawer, window) hard-code `gain_pos = 5` as a local variable of select_action:
the position command is clip(shape_diff(target - effector) * gain_pos, -1, 1), with shape_diff enforcing a minimum norm
of 0.4. `with_gain(cls)` returns a subclass whose select_action is the installed oracle's own source with that one line
replaced by `gain_pos = self._gain_pos`, compiled in the oracle module's namespace. Everything else (phases,
thresholds, yaw gain 3, clipping, step limits, reset) is OGBench's code unchanged. experiments/w5c/check_gain_oracles.py
verifies that gain 5 reproduces the original oracles' actions exactly and that other gains change them.

make_agents(env, env_name, gain_pos) builds the per-task oracle dict exactly as OGBench's generate_manipspace.py does
for its 'noisy' (markov) datasets: cube only for cube envs; cube (max_step 100), button, drawer and window for scene.
"""
import inspect
import sys
import textwrap

from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle

ORIGINAL_LINE = 'gain_pos = 5'


def with_gain(cls):
    """Subclass of an OGBench markov oracle with gain_pos as a constructor argument (default 5, OGBench's value)."""
    lines = textwrap.dedent(inspect.getsource(cls.select_action)).splitlines()
    hits = [i for i, line in enumerate(lines) if line.strip() == ORIGINAL_LINE]
    if len(hits) != 1:
        raise RuntimeError(f'{cls.__name__}.select_action: expected one "{ORIGINAL_LINE}" line, found {len(hits)} '
                           '(OGBench changed; re-check the gain-shift oracles)')
    line = lines[hits[0]]
    lines[hits[0]] = line[:len(line) - len(line.lstrip())] + 'gain_pos = self._gain_pos'
    namespace = {}
    exec(compile('\n'.join(lines) + '\n', f'<{cls.__name__}.select_action with gain_pos>', 'exec'),
         dict(vars(sys.modules[cls.__module__])), namespace)

    def __init__(self, *args, gain_pos=5.0, **kwargs):
        cls.__init__(self, *args, **kwargs)
        self._gain_pos = float(gain_pos)

    return type(f'Gain{cls.__name__}', (cls,), {
        '__init__': __init__, 'select_action': namespace['select_action'], '__module__': __name__,
        '__doc__': f'{cls.__name__} with the position gain as a parameter (OGBench: 5).'})


GainCubeMarkovOracle = with_gain(CubeMarkovOracle)
GainButtonMarkovOracle = with_gain(ButtonMarkovOracle)
GainDrawerMarkovOracle = with_gain(DrawerMarkovOracle)
GainWindowMarkovOracle = with_gain(WindowMarkovOracle)


def make_agents(env, env_name, gain_pos=None, min_norm=0.4):
    """Per-task oracles as generate_manipspace.py builds them for markov data; gain_pos None = OGBench's originals."""
    if gain_pos is None:
        cube, button, drawer, window = CubeMarkovOracle, ButtonMarkovOracle, DrawerMarkovOracle, WindowMarkovOracle
        kw = {}
    else:
        cube, button, drawer, window = (GainCubeMarkovOracle, GainButtonMarkovOracle, GainDrawerMarkovOracle,
                                        GainWindowMarkovOracle)
        kw = dict(gain_pos=gain_pos)
    if 'cube' in env_name:
        return {'cube': cube(env=env, min_norm=min_norm, **kw)}
    if 'scene' in env_name:
        return {'cube': cube(env=env, min_norm=min_norm, max_step=100, **kw),
                'button': button(env=env, min_norm=min_norm, **kw),
                'drawer': drawer(env=env, min_norm=min_norm, **kw),
                'window': window(env=env, min_norm=min_norm, **kw)}
    raise ValueError(f'no markov oracles for {env_name}')
