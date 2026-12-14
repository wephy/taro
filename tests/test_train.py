"""Test training end to end on problems small enough for a processor."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import taro
from taro import grad, grad2, laplacian, sampling
from taro.reference import Reference
from taro.train import Training, sample
from taro.viewer import NOTE
from taro.weights import BALANCES

PI = jnp.pi


def poisson():
    """-u_xx - u_yy = f on the unit square, with u = sin(pi x) sin(pi y)."""
    exact = lambda x: jnp.sin(PI * x[0]) * jnp.sin(PI * x[1])

    def pde(u, x):
        return grad2(u, x, 0) + grad2(u, x, 1) + 2 * PI ** 2 * exact(x)

    return taro.Problem(
        name="poisson", space=[(0.0, 1.0), (0.0, 1.0)], exact=exact,
        conditions={
            "pde": taro.Condition(pde, sampling.interior, n=1024),
            "bc": taro.Condition(lambda u, x: u(x)[0], sampling.boundary, n=256),
        })


def wave(observe):
    """u_tt = u_xx, periodic, with the travelling wave u = sin(pi (x - t))."""
    exact = lambda x: jnp.sin(PI * (x[0] - x[1]))
    u_of = lambda u: (lambda x: u(x)[0])

    def pde(u, x):
        return {"wave": grad2(u_of(u), x, 1) - grad2(u_of(u), x, 0)}

    return taro.Problem(
        name="wave", space=[(-1.0, 1.0)], time=(0.0, 0.5), exact=exact,
        conditions={
            "pde": taro.Condition(pde, sampling.interior, n=1024, time_bins=2),
            "ic": taro.Initial(
                lambda x: [exact(x), -PI * jnp.cos(PI * (x[0] - x[1]))],
                sampling.initial_line, n=256, observe=observe),
        })


def small(problem, hidden=(16, 16), **settings):
    """Return the settings of a short run of a small network."""
    return taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=hidden),
        **(dict(batch_size=256, max_steps=20, cache=None) | settings))


def balanced(run, quantity):
    """Report whether the first iteration of a run was taken on a balance of quantity.

    The energies are measured through a sketch, which differs between the
    iteration that set the weights and this one.
    """
    a, b = BALANCES[quantity]
    first = run.history[0]
    eta = np.array(first["losses_before"]) ** a * np.array(first["energies"]) ** b
    return np.allclose(first["weights"] * eta, (first["weights"] * eta)[0], rtol=0.2)


def test_a_steady_problem_trains_and_reloads(tmp_path):
    """Every step meets its target, the loss falls, and the run can be reloaded."""
    problem = poisson()
    config = taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=(16, 16)),
        batch_size=256, max_steps=40)
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert run.info["conditions"] == ["pde", "bc"]
    assert run.info["parameters"] == taro.n_parameters(config.network(jax.random.PRNGKey(0)))

    # After the first level of a search, every trial step is a new one, and
    # the step that is taken meets the target more closely for it
    for line in run.history:
        lengths = np.concatenate(line["trial_radii"])
        assert len(np.unique(np.round(np.log(lengths), 9))) == len(lengths)
    assert np.allclose(run.series("rho"), run.series("target"), atol=0.005)

    # The first iteration is taken on the balance of the initial network:
    # equal gradient bounds, up to the sketch that measures the energies
    first = run.history[0]
    bounds = np.array(first["weights"]) * np.sqrt(
        np.array(first["losses_before"]) * np.array(first["energies"]))
    assert np.allclose(bounds, bounds[0], rtol=0.2)
    assert run.series("loss")[-1] < 0.05 * run.series("loss")[0]
    assert np.all(run.series("accepted"))

    # The gradient of the objective is the sum of those of the conditions
    last = run.history[-1]
    assert last["gradient"] <= sum(last["gradients"]) * (1 + 1e-12)
    assert np.allclose(np.array(last["gradients_unweighted"]) * last["weights"],
                       last["gradients"])
    assert run.info["subdomains"][0]["absolute_error"]["u"] > 0

    again = taro.load(tmp_path / "poisson", config)
    x = np.array([[0.3, 0.6]])
    assert np.allclose(again(x), run(x))
    assert len(again.history) == run.info["iterations"]
    assert (tmp_path / "poisson" / "frames.jsonl").read_text()


def test_a_truncation_is_tested_below_every_step_of_its_search(tmp_path):
    """A search that measures a step below the lambda tested is made again, on a longer one."""
    problem = poisson()
    config = small(problem, hidden=(32, 32), gk_lambda_margin=10.0, max_steps=25)
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert not np.any(run.series("dense"))
    assert np.all(run.series("q") < run.info["parameter_sketch"])
    assert np.all(run.series("passed")) and np.all(run.series("fidelity") <= 0.05)
    assert np.any(run.series("searches") > 1)
    lowest = np.minimum(run.series("lam"), run.series("lam_lowest"))
    assert np.all(lowest >= run.series("lam_tested"))


def test_a_fixed_truncation_size_is_kept(tmp_path):
    """Every iteration factorises to it, and none falls back or searches twice."""
    problem = poisson()
    config = small(problem, fixed_q=40, gk_block=20, weight_balance="gradient",
                   batch_size={"pde": 256})
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert np.all(run.series("q") == 40)
    assert not np.any(run.series("dense")) and np.all(run.series("searches") == 1)
    assert run.info["batch_sizes"] == dict(pde=(256, 256), bc=(256, 256))
    assert balanced(run, "gradient")
    assert run.series("loss")[-1] < run.series("loss")[0]


def test_the_dense_decomposition_trains_alone(tmp_path):
    """Asked for, it is used at every iteration, at the full size of the sketch."""
    problem = poisson()
    config = small(problem, factorisation="svd", weight_balance="loss")
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert np.all(run.series("dense")) and np.all(run.series("searches") == 1)
    assert np.all(run.series("q") == run.info["parameter_sketch"])
    assert balanced(run, "loss")
    assert run.series("loss")[-1] < 0.5 * run.series("loss")[0]


def test_plain_steps_meet_a_fixed_target(tmp_path):
    """Without the correction of a step there is no curvature to set the target from."""
    problem = poisson()
    config = small(problem, geodesic=False, target_rho=0.3, weight_balance="jacobian")
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert np.all(run.series("chi") == 0.0) and np.all(run.series("target") == 0.3)
    assert np.allclose(run.series("rho"), 0.3, atol=0.005)
    assert balanced(run, "jacobian")
    assert run.series("loss")[-1] < 0.05 * run.series("loss")[0]

    # With the correction, a fixed target is still a choice
    fixed = small(problem, target_rho_curvature=False, max_steps=5)
    run = taro.train(problem, fixed, out=tmp_path / "fixed")
    assert np.all(run.series("target") == 0.1) and np.any(run.series("chi") > 0.0)


def test_a_search_of_one_level_trains_from_equal_weights(tmp_path):
    """Its record holds that level alone, with the errors and the frames asked for."""
    problem = poisson()
    config = small(problem, telescope_levels=1, n_probes=4, weights_start_balanced=False,
                   error_every=1, snapshot_every=10, max_steps=40)
    run = taro.train(problem, config, out=tmp_path / "poisson")
    assert all(np.shape(line["trial_radii"]) == (1, 4) for line in run.history)
    assert all(line["error"]["u"] > 0 for line in run.history)
    frames = (tmp_path / "poisson" / "frames.jsonl").read_text().splitlines()
    assert [json.loads(frame)["iteration"] for frame in frames] == [1, 10, 20, 30, 40]

    # The weights start at one, and move towards the balance at the rate alpha
    first, second = run.history[:2]
    assert first["weights"] == [1.0, 1.0] and second["weights"] != [1.0, 1.0]
    # A rejected iteration had no trial step with a positive envelope ratio: its shortest step went uphill
    assert all(line["accepted"] or line["trial_rhos"][0][0] <= 0 for line in run.history)
    assert run.series("loss")[-1] < 1e-4 * run.series("loss")[0]


def test_a_seed_fixes_the_network_and_the_points(tmp_path):
    """The same seed draws the same run, and another seed another."""
    problem = poisson()
    drawn = [Training(problem, small(problem, seed=seed), out=tmp_path / name)
             for name, seed in (("a", 0), ("b", 0), ("c", 1))]
    a, b, c = (jax.flatten_util.ravel_pytree((t.params, t.rows))[0] for t in drawn)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_a_separable_network_trains_in_time(tmp_path):
    """The heat equation: time is one more input, on the whole of its interval."""
    exact = lambda x: jnp.exp(-PI ** 2 * x[1]) * jnp.sin(PI * x[0])

    def pde(u, x):
        return grad(lambda x: u(x)[0], x, 1) - laplacian(u, x, axes=(0,))[0]

    problem = taro.Problem(
        name="heat", space=[(0.0, 1.0)], time=(0.0, 0.1), exact=exact,
        conditions={
            "pde": taro.Condition(pde, sampling.interior, n=1024),
            "ic": taro.Initial(lambda x: jnp.sin(PI * x[0]), sampling.initial, n=256),
            "bc": taro.Condition(lambda u, x: u(x)[0], sampling.spatial_boundary, n=256),
        })
    network = lambda key: taro.SeparableNetwork(key, problem, rank=6, hidden=(10,), head=(6,))
    config = taro.Config(network=network, batch_size=256, max_steps=30, cache=None)
    run = taro.train(problem, config, out=tmp_path / "heat")
    assert run.info["max_radius"] == 3.0 and run.info["subdomains"][0]["t1"] == 0.1
    assert np.all(run.series("accepted"))
    assert run.series("loss")[-1] < 0.1 * run.series("loss")[0]

    # In time subdomains it would start each one from a product of small changes
    with pytest.raises(ValueError):
        Training(problem, taro.Config(network=network, dt=0.05), out=tmp_path / "subdomains")


class Identified(eqx.Module):
    """A solution u, with the unknown coefficient of its equation."""
    u: taro.SineNetwork
    k: jax.Array

    def __call__(self, x):
        """Evaluate the solution at one point."""
        return self.u(x)


def test_a_coefficient_is_identified_with_the_solution(tmp_path):
    """-u'' = k u, with u = sin(pi x) measured: k is trained as a parameter, to pi^2."""
    x = np.linspace(0.0, 1.0, 64)
    measured = np.column_stack([x, np.sin(np.pi * x)])

    def pde(model, x):
        u = lambda x: model(x)[0]
        return grad2(u, x, 0) + model.k * u(x)

    problem = taro.Problem(
        name="identify", space=[(0.0, 1.0)],
        conditions={
            "pde": taro.Condition(pde, sampling.interior, n=512),
            "data": taro.Condition(lambda model, row: model(row[:1])[0] - row[1], measured),
        })
    config = taro.Config(
        network=lambda key: Identified(
            taro.SineNetwork(key, problem, hidden=(16, 16)), jnp.asarray(5.0)),
        batch_size=64, max_steps=40, cache=None)
    run = taro.train(problem, config, out=tmp_path / "identify")
    k = float(run.subdomains[-1][2].k)
    assert abs(k - np.pi ** 2) < 0.1 * abs(5.0 - np.pi ** 2)
    assert float(taro.load(tmp_path / "identify", config).subdomains[-1][2].k) == k


def test_a_build_that_does_not_fit_takes_smaller_batches(tmp_path):
    """Each condition goes to the next size down that divides its points."""
    problem = poisson()
    training = Training(problem, small(problem, batch_size="auto"), out=tmp_path / "poisson")
    optimiser, asked = training.optimiser, []
    build = optimiser.build

    def short_of_memory(*args, batch_sizes, **settings):
        asked.append(batch_sizes)
        if len(asked) == 1:
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
        return build(*args, batch_sizes=batch_sizes, **settings)

    optimiser.build = short_of_memory
    sizes = optimiser.tune(
        training.params, training.static, optimiser.init(training.key), training.residuals,
        training.rows, training.weights(), training.groups, list(problem.conditions))
    assert asked == [(1024, 256), (512, 128)]
    assert sizes == dict(pde=(512, 1024), bc=(128, 256))


def test_a_run_is_in_double_precision(tmp_path):
    """The parameters are double, and so are points given in single precision."""
    problem = poisson()
    points = np.random.default_rng(0).random((1024, 2), np.float32)
    problem.conditions["pde"] = taro.Condition(
        problem.conditions["pde"].residual, points)
    config = taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=(16, 16)),
        batch_size=256, max_steps=2)
    training = Training(problem, config, out=tmp_path / "poisson")
    arrays = jax.tree_util.tree_leaves((training.params, training.rows))
    assert {x.dtype for x in arrays} == {jnp.dtype("float64")}


def test_time_subdomains_hand_over_the_state(tmp_path):
    """Two subdomains of a second-order problem continue each other."""
    observe = lambda u, x: [u(x)[0], grad(lambda x: u(x)[0], x, 1)]
    problem = wave(observe)
    config = taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=(16, 16), periodic=True),
        dt=0.25, batch_size=256, max_steps=40)
    run = taro.train(problem, config, out=tmp_path / "wave")
    first, second = run.info["subdomains"]
    assert (first["t1"], second["t0"]) == (0.25, 0.25)

    # The second network starts close to the first one at the boundary
    x = np.array([[0.2, 0.25]])
    before, after = (np.asarray(net(jnp.asarray(x[0]))) for _, _, net in run.subdomains)
    assert abs(before - after) < 0.5
    assert run.info["conditions"] == ["pde.wave[0]", "pde.wave[1]", "ic.0", "ic.1"]

    # A reloaded run carries the time window of each subdomain
    again = taro.load(tmp_path / "wave", config)
    x = np.array([[0.2, 0.1], [0.2, 0.4]])
    assert np.allclose(again(x), run(x))


def test_an_unknown_setting_is_refused():
    """A name that is not a setting is an error, as for any keyword."""
    with pytest.raises(TypeError):
        taro.Config(network=None, no_such_setting=0.0)


def test_without_a_residual_sketch_every_row_is_kept(tmp_path):
    """The model then holds the gradient and the energies exactly."""
    problem = poisson()
    config = taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=(16, 16)),
        n_hashes=0, parameter_sketch=150, batch_size=256, max_steps=2, cache=None)
    training = Training(problem, config, out=tmp_path / "poisson")
    training.compile()
    optimiser, weights = training.optimiser, training.weights()
    model = optimiser.build(
        training.params, training.static, training.key, training.residuals,
        training.rows, weights, training.groups, **optimiser.sketch,
        batch_sizes=optimiser.batch_sizes)
    assert model.J.shape == (1024 + 256, 150)
    assert np.isclose(jnp.linalg.norm(model.J.T @ model.r), model.gradient)
    energy = sum(float(w[0, 0] * e[0, 0]) for w, e in zip(weights, model.energies))
    assert np.isclose(jnp.sum(model.J ** 2), energy)


def test_points_are_drawn_afresh(tmp_path):
    """With no residual sketch and new points at every iteration, the loss falls."""
    problem = poisson()
    config = taro.Config(
        network=lambda key: taro.SineNetwork(key, problem, hidden=(16, 16)),
        n_hashes=0, refresh_every=1, batch_size=256, max_steps=30, cache=None)
    training = Training(problem, config, out=tmp_path / "poisson")
    training.compile()
    first = np.asarray(training.rows[0])
    training.solve(0)
    assert not np.allclose(training.rows[0], first)
    run = training.run
    assert run.info["residual_sketch"] == 1024 + 256
    assert run.series("loss")[-1] < 0.1 * run.series("loss")[0]


def test_given_points_are_imposed_in_their_subdomain():
    """Data count in the subdomain that holds their time; a given state starts each one."""
    exact = lambda x: jnp.sin(PI * (x[0] - x[1]))
    t = np.linspace(0.0, 0.5, 64)
    data = np.column_stack([np.zeros(64), t, np.sin(-PI * t)])
    start = np.column_stack([np.linspace(-1.0, 1.0, 16), np.zeros(16)])
    problem = taro.Problem(
        name="wave", space=[(-1.0, 1.0)], time=(0.0, 0.5),
        conditions={
            "data": taro.Condition(lambda u, row: u(row[:2])[0] - row[2], data),
            "ic": taro.Initial(exact, start),
        })
    previous = taro.SineNetwork(jax.random.PRNGKey(0), problem, hidden=(8,))
    (rows, state), _ = sample(problem, jax.random.PRNGKey(1), 0.25, 0.5, previous)
    assert np.array_equal(rows[:, -1], t >= 0.25)
    assert np.all(state[:, 1] == 0.25) and np.all(state[:, -1] == 1.0)
    assert np.allclose(state[:, 2], jax.vmap(previous)(state[:, :2])[:, 0])


def test_a_run_that_fails_is_recorded_as_stopped(tmp_path, monkeypatch):
    """The error is raised, and the record of the run no longer says it is running."""
    problem = poisson()
    config = taro.Config(network=lambda key: taro.SineNetwork(key, problem, hidden=(8,)))

    def fail(training):
        raise RuntimeError("the device has no memory left")

    monkeypatch.setattr(Training, "compile", fail)
    with pytest.raises(RuntimeError):
        taro.train(problem, config, out=tmp_path / "poisson")
    assert taro.load(tmp_path / "poisson").info["status"] == "stopped"


def test_a_run_ended_by_sigterm_is_recorded_as_stopped(tmp_path):
    """SIGTERM ends a run as Ctrl-C does, and the handler held before is restored."""
    script = tmp_path / "terminated.py"
    script.write_text(textwrap.dedent("""
        import sys, time
        import jax.numpy as jnp
        import taro
        from taro import grad2, sampling
        from taro.train import Training

        exact = lambda x: jnp.sin(jnp.pi * x[0])
        problem = taro.Problem(
            name="line", space=[(0.0, 1.0)], exact=exact,
            conditions={
                "pde": taro.Condition(lambda u, x: grad2(u, x, 0) + jnp.pi ** 2 * exact(x),
                                      sampling.interior, n=256),
                "bc": taro.Condition(lambda u, x: u(x)[0], sampling.boundary, n=16),
            })
        config = taro.Config(network=lambda key: taro.SineNetwork(key, problem, hidden=(8,)),
                             cache=None)

        # Slow the run, so that it is still training when the signal comes
        record = Training.record
        def held(self, *args):
            record(self, *args)
            time.sleep(0.5)
        Training.record = held
        taro.train(problem, config, out=sys.argv[1])
        """))
    out = tmp_path / "line"
    root = Path(taro.__file__).parent.parent
    env = os.environ | {"PYTHONPATH": os.pathsep.join(
        [str(root), *filter(None, [os.environ.get("PYTHONPATH")])])}
    process = subprocess.Popen([sys.executable, str(script), str(out)], env=env)
    try:
        deadline = time.monotonic() + 600
        while not ((out / "iterations.jsonl").exists()
                   and (out / "iterations.jsonl").read_text()):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.2)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 128 + signal.SIGTERM
    finally:
        process.kill()
    assert taro.load(out).info["status"] == "stopped"

    # In the process that called it, the handler is the one held before
    problem = poisson()
    held = lambda number, frame: None
    previous = signal.signal(signal.SIGTERM, held)
    try:
        with pytest.raises(ValueError):
            taro.train(problem, taro.Config(
                network=lambda key: taro.SineNetwork(key, problem, hidden=(8,)),
                fixed_weights={"nothing": 1.0}, cache=None), out=tmp_path / "poisson")
        assert signal.getsignal(signal.SIGTERM) is held
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_run_names_its_page_on_a_viewer_that_serves_it(tmp_path, monkeypatch, capsys):
    """The note of a viewer above a run gives its address, before anything is compiled."""
    problem = poisson()
    config = taro.Config(network=lambda key: taro.SineNetwork(key, problem, hidden=(8,)))

    def stop(training):
        raise KeyboardInterrupt

    monkeypatch.setattr(Training, "compile", stop)
    (tmp_path / NOTE).write_text("http://127.0.0.1:8642/")
    for out in (tmp_path / "poisson", tmp_path / "kit" / "runs" / "poisson-2"):
        with pytest.raises(KeyboardInterrupt):
            taro.train(problem, config, out=out)
        assert f"Page: http://127.0.0.1:8642/?run={out.name}\n" in capsys.readouterr().out

    # Not from a viewer that does not list the run
    with pytest.raises(KeyboardInterrupt):
        taro.train(problem, config, out=tmp_path / "a" / "b" / "poisson-3")
    assert "Page:" not in capsys.readouterr().out


def test_mistakes_are_refused(tmp_path):
    """A setting or a problem that would be quietly misread raises instead."""
    with pytest.raises(ValueError):
        taro.Config(network=None, factorisation="qr")
    with pytest.raises(ValueError):
        taro.Config(network=None, weight_balance="energy")

    problem = poisson()
    config = taro.Config(network=lambda key: taro.SineNetwork(key, problem, hidden=(8,)),
                         fixed_weights={"boundary": 1.0})
    with pytest.raises(ValueError):
        Training(problem, config, out=tmp_path / "poisson")

    # A run started where another is, and a batch that does not divide its points
    Training(problem, small(problem), out=tmp_path / "taken")
    with pytest.raises(FileExistsError):
        Training(problem, small(problem), out=tmp_path / "taken")
    with pytest.raises(ValueError):
        Training(problem, small(problem, batch_size=100), out=tmp_path / "batch").compile()

    # Time bins without time, and outputs that would go unmeasured
    with pytest.raises(ValueError):
        taro.Problem(name="steady", space=[(0.0, 1.0)], conditions={
            "pde": taro.Condition(lambda u, x: u(x)[0], sampling.interior, n=8, time_bins=2)})
    two = taro.Problem(name="two", space=[(0.0, 1.0)], conditions={},
                       exact=lambda x: jnp.stack([x[0], -x[0]]))
    with pytest.raises(ValueError):
        Reference(two)


def test_scalar_conditions_are_named_by_keys_outputs_and_intervals():
    """A dot names a residual among several, brackets an interval of time."""
    u_of = lambda u: (lambda x: u(x)[0])
    pair = lambda u, x: {"u": u(x)[0], "u_x": grad(u_of(u), x, 0)}
    unnamed = lambda u, x: [u(x)[0], u(x)[1]]
    problem = taro.Problem(
        name="named", space=[(0.0, 1.0)], time=(0.0, 1.0), outputs=("u", "v"),
        conditions={
            "pde": taro.Condition(lambda u, x: {"u": u(x)[0], "v": u(x)[1]},
                                  sampling.interior, n=8, time_bins=2),
            "flux": taro.Condition(lambda u, x: u(x)[0], sampling.interior, n=8, time_bins=3),
            "ic": taro.Initial(lambda x: jnp.zeros(2), sampling.initial_line, n=8),
            "ic_s": taro.Initial(lambda x: {"u": 0.0, "u_x": 0.0}, sampling.initial_line,
                                 n=8, observe=pair),
            "ic_n": taro.Initial(lambda x: jnp.zeros(2), sampling.initial_line, n=8,
                                 observe=unnamed),
            "bc": taro.Condition(unnamed, sampling.spatial_boundary, n=8),
        })
    network = taro.SineNetwork(jax.random.PRNGKey(0), problem, hidden=(10,), outputs=2)
    assert taro.condition_names(problem, network) == [
        "pde.u[0]", "pde.v[0]", "pde.u[1]", "pde.v[1]", "flux[0]", "flux[1]", "flux[2]",
        "ic.u", "ic.v", "ic_s.u", "ic_s.u_x", "ic_n.0", "ic_n.1", "bc.0", "bc.1"]

    # A state named otherwise than what is observed is refused
    problem.conditions["ic_s"] = taro.Initial(
        lambda x: {"u_x": 0.0, "u": 0.0}, sampling.initial_line, n=8, observe=pair)
    with pytest.raises(ValueError, match="same order"):
        taro.condition_names(problem, network)

    # A single output, observed by default, keeps the name of its condition
    single = taro.Problem(name="single", space=[(0.0, 1.0)], time=(0.0, 1.0), conditions={
        "ic": taro.Initial(lambda x: 0.0, sampling.initial_line, n=8)})
    network = taro.SineNetwork(jax.random.PRNGKey(0), single, hidden=(10,))
    assert taro.condition_names(single, network) == ["ic"]
