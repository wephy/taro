"""Test the exits of a run, and the hand-over between time subdomains."""

import jax.numpy as jnp
import numpy as np
import pytest

import taro
from taro import grad, grad2, sampling
from taro.dsgnar import State
from taro.stages import Stages, stage_one_over, stalled, target_from_curvature
from taro.train import subdomain_bounds

PI = jnp.pi


def after(length, accepted, shortest):
    """Return the stages after one iteration with this step and search."""
    stages = Stages(taro.Config(network=None))
    record = dict(loss=1.0, chi=0.5, length=length, accepted=accepted,
                  trial_radii=jnp.array([[shortest, 1e-3], [1e-3, 1.0]]))
    stages.update(State(radius=length, lam=1.0, key=None), record)
    return stages


def test_a_run_ends_when_its_search_runs_out_of_lengths():
    """On a step of the minimum length, or when no step lowers the loss."""
    shortest = 9.999999999999999e-09    # the minimum, as the search rounds it
    assert after(shortest, True, shortest).exit == "step length at its minimum"
    assert after(1e-3, False, shortest).exit == "no step lowers the loss"

    # A short step is not the shortest, and a failed search may yet go lower
    assert after(5e-8, True, shortest).exit is None
    assert after(1e-3, False, 1e-5).exit is None


def test_stage_two_starts_on_a_rebound_of_lambda():
    """Once the gate is open, and over the history the test is told to read."""
    lams = np.concatenate([10.0 ** np.linspace(0, -20, 25), 10.0 ** np.linspace(-20, -17, 30)])
    still = np.ones(len(lams))
    assert stage_one_over(lams, still, 30, 8.0, 5.0)

    # A rebound that 30 iterations show is not yet one over 60
    assert not stage_one_over(lams, still, 60, 8.0, 5.0)

    # A subdomain that starts from the one before: lambda starts low, and the
    # loss has to have fallen far enough for its rebound to count
    warm = np.concatenate([10.0 ** np.linspace(-14, -15, 25), 10.0 ** np.linspace(-15, -14, 30)])
    fallen = 10.0 ** np.linspace(-3, -9, len(warm))
    assert not stage_one_over(warm, still, 30, 8.0, 5.0)
    assert stage_one_over(warm, fallen, 30, 8.0, 5.0)
    assert not stage_one_over(warm, fallen, 30, 8.0, 8.0)


def test_a_run_ends_when_its_loss_stalls():
    """Two windows are compared, once there are two: the later must be lower by a fraction."""
    falling = 10.0 ** -np.linspace(0.0, 4.0, 40)
    flat = np.full(40, 1e-9)
    assert not stalled(falling, 20, 0.1) and stalled(flat, 20, 0.1)
    assert not stalled(flat[:39], 20, 0.1)
    assert stalled(np.concatenate([np.ones(20), np.full(20, 0.95)]), 20, 0.1)


def test_the_first_target_rises_with_the_curvature():
    """From the median of the last curvatures, between its two limits."""
    assert target_from_curvature([1.0]) == 0.15
    assert np.isclose(target_from_curvature([0.5, 0.5, 9.0]), 0.05)
    assert target_from_curvature([1e-3]) == 0.02 and target_from_curvature([50.0]) == 0.3
    assert target_from_curvature([50.0] + [1.0] * 10) == 0.15


def test_subdomains_may_have_unequal_lengths():
    """Given the times at which they meet, the run ends at the last of them."""
    problem = wave()
    assert subdomain_bounds(problem, taro.Config(network=None, dt=0.2)) == [
        (0.0, 0.2), (0.2, 0.4), (0.4, 0.5)]
    config = taro.Config(network=None, subdomain_boundaries=(0.0, 0.05, 0.15, 0.4))
    assert subdomain_bounds(problem, config) == [(0.0, 0.05), (0.05, 0.15), (0.15, 0.4)]
    for wrong in ((0.1, 0.5), (0.0, 0.3, 0.2), (0.0, 0.6), (0.0,)):
        with pytest.raises(ValueError):
            subdomain_bounds(problem, taro.Config(network=None, subdomain_boundaries=wrong))


def wave():
    """u_tt = u_xx, periodic, with the travelling wave u = sin(pi (x - t))."""
    exact = lambda x: jnp.sin(PI * (x[0] - x[1]))
    u_of = lambda u: (lambda x: u(x)[0])
    observe = lambda u, x: [u(x)[0], grad(u_of(u), x, 1)]
    return taro.Problem(
        name="wave", space=[(-1.0, 1.0)], time=(0.0, 0.5), exact=exact,
        conditions={
            "pde": taro.Condition(
                lambda u, x: grad2(u_of(u), x, 1) - grad2(u_of(u), x, 0),
                sampling.interior, n=1024),
            "ic": taro.Initial(
                lambda x: [exact(x), -PI * jnp.cos(PI * (x[0] - x[1]))],
                sampling.initial_line, n=256, observe=observe),
        })
