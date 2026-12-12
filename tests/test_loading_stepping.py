import numpy as np
import pytest

from h2fatigue.loading import CyclicLoad
from h2fatigue.stepping import StepController, StepTooSmall


def test_load_shape_and_ratio():
    load = CyclicLoad(maximum=2.0, ratio=0.1, period=1.0, ramp_first=False)
    assert float(load.value(0.0)) == pytest.approx(0.2)
    assert float(load.value(0.5)) == pytest.approx(2.0)
    assert float(load.value(1.0)) == pytest.approx(0.2)


def test_first_cycle_ramps_from_zero_then_cycles():
    load = CyclicLoad(maximum=1.0, ratio=0.5, period=2.0, ramp_first=True)
    assert float(load.value(0.0)) == 0.0
    assert float(load.value(1.0)) == pytest.approx(1.0)
    assert float(load.value(2.0)) == pytest.approx(0.5)


def test_hold_keeps_peak():
    load = CyclicLoad(maximum=1.0, period=1.0, hold=True)
    assert float(load.value(3.3)) == pytest.approx(1.0)


def test_steps_resolve_every_cycle_and_hit_each_peak():
    load = CyclicLoad(maximum=1.0, ratio=0.1, period=3e-4, ramp_first=False)
    ctl = StepController(period=load.period, n_min=20)
    t, t_end, times = 0.0, 5 * load.period, [0.0]
    while t < t_end - 1e-15:
        dt = ctl.propose(t, t_end, load.next_turning_point(t))
        t += dt
        times.append(t)
        ctl.accepted(iterations=1)                 # easy steps: the controller tries to grow
    times = np.array(times)
    assert np.max(np.diff(times)) <= load.period / 20 * (1 + 1e-9)
    peaks = (np.arange(5) + 0.5) * load.period
    for p in peaks:
        assert np.min(np.abs(times - p)) < 1e-12 * load.period
    assert float(load.value(peaks).min()) == pytest.approx(1.0)


def test_failed_step_halves_and_stops_at_floor():
    ctl = StepController(period=1.0, n_min=10, dt=0.1, dt_min=0.02)
    ctl.rejected(0.1)
    assert ctl.dt == pytest.approx(0.05)
    ctl.rejected(0.05)
    with pytest.raises(StepTooSmall):
        ctl.rejected(0.025)


def test_controller_rejects_too_few_steps_per_cycle():
    with pytest.raises(ValueError):
        StepController(period=1.0, n_min=2)


def run_fixed(ctl, load, cycles, fail_at=(), start=0.0):
    """Drive a fixed-step controller; a step starting at a time in fail_at fails once."""
    t, t_end, times, failed = start, cycles * load.period, [start], set()
    while t < t_end - 1e-15:
        dt = ctl.propose(t, t_end, load.next_turning_point(t))
        key = round(t / load.period, 9)
        if key in fail_at and key not in failed:
            failed.add(key)
            ctl.rejected(dt)
            continue
        t += dt
        times.append(t)
        ctl.accepted(iterations=8)                 # many iterations: must not change a fixed step
    return np.array(times)


def test_fixed_steps_split_a_failed_step_and_return_to_the_grid():
    load = CyclicLoad(maximum=1.0, ratio=0.1, period=3e-4, ramp_first=True)
    ctl = StepController(period=load.period, n_min=16, fixed=True)
    grid = load.period / 16
    times = run_fixed(ctl, load, cycles=2, fail_at={round(5 / 16, 9)})
    steps = np.diff(times)
    # one interval split in two, every other step the full grid step
    assert len(steps) == 2 * 16 + 1
    assert np.sum(np.isclose(steps, grid, rtol=1e-9)) == 2 * 16 - 1
    assert np.sum(np.isclose(steps, grid / 2, rtol=1e-9)) == 2
    on_grid = times / grid
    assert np.sum(np.abs(on_grid - np.round(on_grid)) < 1e-9) == len(times) - 1
    assert ctl.rejections == 1 and ctl.dt == grid


def test_fixed_steps_resumed_with_a_small_step_rejoin_the_grid():
    load = CyclicLoad(maximum=1.0, ratio=0.1, period=3e-4, ramp_first=True)
    grid = load.period / 16
    ctl = StepController(period=load.period, n_min=16, fixed=True, dt=grid / 8)
    times = run_fixed(ctl, load, cycles=1, start=3 * grid + grid / 8)
    steps = np.diff(times)
    assert np.allclose(steps[:7], grid / 8, rtol=1e-9)     # the small steps reach the next grid point
    assert np.allclose(steps[7:], grid, rtol=1e-9)         # then every step is the full step
    assert times[7] == pytest.approx(4 * grid, rel=1e-12)


def test_turning_points_and_grid_points_move_forward_at_high_cycle_counts():
    # t / half loses digits at high cycle counts; the next turning point must still lie ahead.
    load = CyclicLoad(maximum=1.0, ratio=0.1, period=3e-4, ramp_first=False)
    half = load.period / 2
    for k in (26671, 10**6 + 1, 10**7 + 3):
        t = k * half
        assert load.next_turning_point(t) > t
        assert load.next_turning_point(t) == pytest.approx((k + 1) * half, rel=1e-12)
    ctl = StepController(period=load.period, n_min=16, fixed=True)
    t = 26671 * ctl.dt_max
    assert ctl.propose(t, 1e9, load.next_turning_point(t)) > 0
