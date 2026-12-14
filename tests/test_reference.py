"""Test the measurement of a solution: its error, its plot, and the finished subdomains."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import taro
from taro import reference
from taro.reference import Reference

PI = jnp.pi


class Wave(eqx.Module):
    """The wave sin(pi (x - t)) of some amplitude and offset, in place of a network."""
    amplitude: jax.Array
    offset: jax.Array

    def __call__(self, x):
        """Evaluate the wave at one point."""
        return (self.amplitude * jnp.sin(PI * (x[0] - x[1])) + self.offset)[None]


def wave(amplitude=1.0, offset=0.0):
    """Return a wave, and a problem on [-1, 1] x [0, 0.5] that it solves exactly."""
    return Wave(jnp.asarray(amplitude), jnp.asarray(offset))


def problem(**given):
    """Return a problem without conditions, to measure a solution of."""
    return taro.Problem(name="wave", space=[(-1.0, 1.0)], time=(0.0, 0.5),
                        conditions={}, **given)


def test_a_finished_subdomain_is_evaluated_once(monkeypatch):
    """What it gives is kept, and the solution is the same."""
    first, second, third = wave(1.0), wave(1.1), wave(1.2)
    evaluate, evaluated = reference.evaluate, []
    monkeypatch.setattr(reference, "evaluate", lambda network, x: (
        evaluated.append((network, len(x))), evaluate(network, x))[1])
    measured = Reference(problem(exact=wave()))
    subdomains = [(0.0, 0.25, first), (0.25, 0.5, second)]
    measured.errors(subdomains), measured.snapshot(subdomains)

    # The second subdomain trains on: of the first, only the number of its
    # outputs is asked again
    subdomains[1] = (0.25, 0.5, third)
    evaluated.clear()
    errors, (solution, _) = measured.errors(subdomains), measured.snapshot(subdomains)
    assert all(network is third or n == 1 for network, n in evaluated)

    afresh = Reference(problem(exact=wave()))
    assert errors == afresh.errors(subdomains)
    assert np.array_equal(solution, afresh.snapshot(subdomains)[0])


def test_an_output_in_the_gauge_is_compared_up_to_a_constant():
    """A constant added to it is no error, as it is for any other output."""
    found = [(0.0, 0.5, wave(offset=3.0))]
    plain, _ = Reference(problem(exact=wave())).errors(found)
    gauged, absolute = Reference(problem(exact=wave(), gauge=("u",))).errors(found)
    assert plain["u"] > 1.0
    assert gauged["u"] < 1e-14 and absolute["u"] < 1e-14

    # On the plot it is drawn with the constant of the truth, and any other output as it is
    for gauge, apart in (((), 3.0), (("u",), 0.0)):
        solution, truth = Reference(problem(exact=wave(), gauge=gauge)).snapshot(found)
        assert np.allclose(solution - truth, apart, atol=1e-13)


def test_a_reference_file_gives_the_points_and_the_plot(tmp_path):
    """The error is taken at its points in the time solved, and the plot is on its grid."""
    x0, x1 = np.linspace(-1.0, 1.0, 12), np.linspace(0.0, 0.5, 6)
    coords = np.stack(np.meshgrid(x0, x1, indexing="ij"), -1).reshape(-1, 2)
    solution = np.sin(np.pi * (coords[:, 0] - coords[:, 1]))
    np.savez(tmp_path / "wave.npz", coords=coords, solution=solution, plot_x0=x0,
             plot_x1=x1, plot_u=solution.reshape(12, 6), plot_axes=["x", "t"])
    measured = Reference(problem(reference=tmp_path / "wave.npz"))

    subdomains = [(0.0, 0.2, wave(offset=1e-3))]
    relative, absolute = measured.errors(subdomains)
    solved = coords[:, 1] <= 0.2
    assert np.isclose(absolute["u"], 1e-3)
    assert np.isclose(relative["u"], 1e-3 / np.sqrt(np.mean(solution[solved] ** 2)))

    # Beyond the time solved there is no solution yet
    found, truth = measured.snapshot(subdomains)
    assert found.shape == truth.shape == (1, 12, 6)
    assert np.allclose((found - truth)[0, :, x1 <= 0.2], 1e-3)
    assert np.all(np.isnan(found[0, :, x1 > 0.2]))


def test_a_time_a_rounding_error_past_the_subdomain_end_is_measured(tmp_path):
    """A reference time just past the end of the last subdomain belongs to it, with a solution."""
    end = 0.25
    x0, x1 = np.linspace(-1.0, 1.0, 12), np.array([0.0, 0.125, np.nextafter(end, 1.0)])
    coords = np.stack(np.meshgrid(x0, x1, indexing="ij"), -1).reshape(-1, 2)
    solution = np.sin(np.pi * (coords[:, 0] - coords[:, 1]))
    np.savez(tmp_path / "wave.npz", coords=coords, solution=solution)
    measured = Reference(problem(reference=tmp_path / "wave.npz"))

    relative, absolute = measured.errors([(0.0, end, wave(offset=1e-3))])
    assert np.isclose(absolute["u"], 1e-3)
    assert np.isfinite(relative["u"])
