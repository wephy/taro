"""Implement the training of a network on a problem.

A steady problem is one run of DSGNAR. A time-dependent problem is solved
subdomain by subdomain in time: each subdomain is a run of its own, started
from the network of the subdomain before, with that network's solution as its
initial state.
"""

import contextlib
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .config import sketch_sizes
from .dsgnar import DSGNAR
from .networks import is_parameter, max_radius, n_parameters, on_subdomain, perturb
from .problem import Initial, names, vector
from .reference import Reference
from .run import Run
from .stages import Stages
from .viewer import PERIOD, announced, serve
from .weights import balance, flatten

# What is kept of every iteration, beside its weights and its trial steps
RECORDED = ("loss_before", "loss", "lam", "radius", "length", "rho", "pred", "chi",
            "accepted", "bracketed", "from_crossing", "crossing", "undamped",
            "candidate_radii", "candidate_rhos", "candidate_lams",
            "candidate_preds", "candidate_chis", "lam_lowest", "lam_tested",
            "q", "q_needed", "passed", "fidelity", "dense", "searches",
            "sigma_max", "sigma_min", "spectrum", "gradient", "gradient_unweighted")


def say(line, final=True):
    """Print one line on the progress of a run.

    A line that is not final is shown on a terminal only, where the next line
    takes its place.
    """
    if sys.stdout.isatty():
        width = shutil.get_terminal_size().columns - 1
        print(f"\r\033[K{line if final else line[:width]}",
              end="\n" if final else "", flush=True)
    elif final:
        print(line, flush=True)


@contextlib.contextmanager
def quiet():
    """Keep the messages of the compiler out of the output of a run.

    It writes one for every program it reads back from the cache. Its
    failures are raised as errors, and those are seen.
    """
    sys.stderr.flush()
    kept, nowhere = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 2)
    try:
        yield
    finally:
        os.dup2(kept, 2)
        os.close(kept)
        os.close(nowhere)


# The signal that ended the run, once SIGTERM has come
terminated = []


@contextlib.contextmanager
def terminated_as_stopped():
    """End a run on SIGTERM as Ctrl-C ends it: with an exception, which the run records.

    The exception is raised where the signal is handled. Where that is in
    code that ignores exceptions, such as a callback of the garbage
    collector, the run raises it at its next iteration. The handler held
    before is restored afterwards. Signals reach the main thread only: in
    any other nothing is changed.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(number, frame):
        terminated.append(number)
        raise SystemExit(128 + number)

    terminated.clear()
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)
        terminated.clear()


def train(problem, config, out=None, view=False):
    """Train a network on a problem with DSGNAR, and return the run.

    The run is recorded in the directory out, by default runs/<name>-<time>.
    Where taro view is serving that directory, the address of the run's page
    is printed before anything is compiled. Otherwise, with view, the run
    serves a page of its own while it trains.

    A run ended by an exception, by Ctrl-C or by SIGTERM records that it
    stopped.
    """
    with terminated_as_stopped():
        return _train(problem, config, out, view)


def _train(problem, config, out, view):
    """Train, as train does, and return the run."""
    training = Training(problem, config, out, view)
    try:
        training.compile()
        for index in range(len(training.subdomains)):
            training.solve(index)
    except BaseException:
        training.run.info["status"] = "stopped"
        training.run.save()
        raise
    training.run.info.update(status="finished", iterations=training.iteration,
                             seconds=training.seconds)
    training.run.save()
    say(f"Finished: {training.iteration} iterations in {training.seconds:.0f} s. "
        f"To examine the run: taro view {training.run.path}")
    if training.serving:
        # The page is served by this process: let it ask once more, so that
        # it ends on the finished run
        time.sleep(2 * PERIOD)
    return training.run


def condition_labels(problem, network, rows):
    """Return the labels of the residuals of each condition, at its first row."""
    return [c.labels(network, x[0, :-1], problem.dim, problem.outputs)
            for c, x in zip(problem.conditions.values(), rows)]


def condition_names(problem, network, rows=None):
    """Return the names of the scalar conditions of a problem, one for each weight.

    They are the names a run records, in its order. network is any network of
    the problem, such as config.network(key): nothing is trained. rows are
    points of every condition, drawn over the whole time interval by default.
    """
    if rows is None:
        t0, t1 = problem.time or (None, None)
        rows, _ = sample(problem, jax.random.PRNGKey(0), t0, t1, None)
    return [name for (condition, c), labels in zip(
                problem.conditions.items(), condition_labels(problem, network, rows))
            for name in names(condition, labels, c.time_bins)]


def subdomain_bounds(problem, config):
    """Return the time subdomains (t0, t1) of a problem, or one steady subdomain.

    The subdomains have length dt, the last one shorter if need be, unless the
    times at which they meet are given.
    """
    if problem.time is None:
        return [(None, None)]
    t0, t1 = problem.time
    if config.subdomain_boundaries is not None:
        edges = [float(t) for t in config.subdomain_boundaries]
        if not (edges[0] == t0 and edges[-1] <= t1 and len(edges) > 1
                and all(a < b for a, b in zip(edges, edges[1:]))):
            raise ValueError("subdomain_boundaries must rise from the start of "
                             "the time interval, to no later than its end")
        return list(zip(edges, edges[1:]))
    dt = config.dt
    edges = [t0] if dt is None else list(np.arange(t0, t1 - 1e-9 * (t1 - t0), dt))
    return list(zip(edges, edges[1:] + [t1]))


def sample(problem, key, t0, t1, previous):
    """Draw the points of every condition for one time subdomain.

    Returns the rows of each condition, and the group of each row where a
    condition is split in time. A row is a point, any targets, and a weight
    that scales its residuals. previous is the network of the subdomain
    before, which gives the initial state.

    The weight is one, except at a point that was given, not drawn: it has
    weight zero on a subdomain that does not hold its time.
    """
    dim = problem.dim
    rows, groups = [], []
    for condition in problem.conditions.values():
        key, point_key = jax.random.split(key)
        lower, upper = problem.lower.copy(), problem.upper.copy()
        if t0 is not None:
            lower[-1] = t0
            upper[-1] = t1
        x = (condition.points(point_key, condition.n, lower, upper)
             if callable(condition.points) else condition.points)
        # Points stored in another precision are imposed in that of the run
        x = jnp.asarray(x, float)
        t = x[:, dim - 1:dim]
        weight = jnp.ones((len(x), 1))
        if isinstance(condition, Initial) and t0 is not None:
            t = jnp.full_like(t, t0)
            x = x.at[:, dim - 1:dim].set(t)
        elif t0 is not None:
            weight = ((t >= lower[-1]) & (t <= upper[-1])).astype(float)
        rows.append(jnp.concatenate(
            [x, condition.targets(x[:, :dim], previous), weight], axis=1))

        # Split the rows into equal intervals of time
        bins = condition.time_bins
        fraction = (t[:, 0] - lower[-1]) / (upper[-1] - lower[-1])
        groups.append(None if bins == 1 else jnp.clip(
            jnp.floor(bins * fraction), 0, bins - 1).astype(jnp.int32))
    return tuple(rows), tuple(groups)


class Training:
    """A training: the network, the optimiser and the record its subdomains share."""

    def __init__(self, problem, config, out=None, view=False):
        """Draw the network, compile the optimiser and open the record."""
        self.problem, self.config = problem, config
        self.subdomains = subdomain_bounds(problem, config)
        if config.cache:
            jax.config.update("jax_compilation_cache_dir",
                              str(Path(config.cache).expanduser()))
        self.reference = Reference(problem)
        self.iteration, self.seconds, self.started = 0, 0.0, time.perf_counter()

        self.key, network_key = jax.random.split(jax.random.PRNGKey(config.seed))
        network = on_subdomain(config.network(network_key), *self.subdomains[0])
        self.params, self.static = eqx.partition(network, is_parameter)
        n_params = n_parameters(network)

        # The residuals are wrapped once, so that every subdomain reuses what
        # the first one compiled. Each scalar condition has a name and a
        # weight.
        dim, conditions = problem.dim, problem.conditions
        self.residuals = tuple(
            (lambda u, row, c=c: row[-1] * vector(c.at(u, row[:-1], dim)))
            for c in conditions.values())
        self.rows, self.groups = self.sample(0)
        fixed_weights = config.fixed_weights or {}
        unknown = set(fixed_weights) - set(conditions)
        if unknown:
            raise ValueError(f"fixed_weights names no condition: {sorted(unknown)}")
        self.names = condition_names(problem, network, self.rows)
        self.start_weights, fixed = [], []
        for (name, c), labels in zip(conditions.items(),
                                     condition_labels(problem, network, self.rows)):
            shape = (c.time_bins, len(labels))
            self.start_weights.append(np.full(shape, float(fixed_weights.get(name, 1.0))))
            fixed.append(np.full(shape, name in fixed_weights))
        self.fixed = flatten(fixed).astype(bool)

        # An optimiser sized for the network and for the residuals
        n_rows = sum(len(x) * w.shape[1] for x, w in zip(self.rows, self.start_weights))
        parameter_sketch, residual_sketch = sketch_sizes(config, n_params, n_rows)
        longest = config.max_radius or max_radius(network)
        self.optimiser = DSGNAR(config, parameter_sketch, residual_sketch, longest)

        self.run = Run.start(
            out or Path("runs") / f"{problem.name}-{time.strftime('%Y%m%d-%H%M%S')}",
            problem, config, parameters=n_params, parameter_sketch=parameter_sketch,
            residual_sketch=residual_sketch, max_radius=longest,
            conditions=self.names, axes=self.reference.axes, grid=self.reference.grid,
            against_time=self.reference.against_time,
            points={name: len(x) for name, x in zip(conditions, self.rows)})
        say(f"{problem.name} -> {self.run.path}")
        page = announced(self.run.path)
        self.serving = view and page is None
        if page:
            say(f"Page: {page}")
        elif view:
            try:
                serve(self.run.path.parent, self.run.path.name)
            except OSError:
                self.run.info["status"] = "stopped"
                self.run.save()
                raise

    def sample(self, index):
        """Draw the points of subdomain index, with the state it starts from."""
        self.key, key = jax.random.split(self.key)
        previous = self.run.subdomains[-1][2] if index else None
        return sample(self.problem, key, *self.subdomains[index], previous)

    def weights(self):
        """Return the weights every subdomain starts from."""
        return tuple(jnp.asarray(w) for w in self.start_weights)

    def shares(self):
        """Return, for each weight, the share of its condition's points it covers.

        It is one, except where a condition is split in time.
        """
        return flatten([
            np.ones(w.shape) if group is None else
            (np.bincount(np.asarray(group), minlength=len(w)) / len(group))[:, None]
            * np.ones(w.shape) for w, group in zip(self.start_weights, self.groups)])

    def compile(self):
        """Choose the batch sizes, and compile every path with a few iterations.

        The iterations are discarded: the run starts from the initial network,
        on the weights that balance its conditions there.
        """
        optimiser, start = self.optimiser, time.perf_counter()
        say("Compiling ...", final=False)
        state, weights = optimiser.init(self.key), self.weights()
        with quiet():
            self.run.info["batch_sizes"] = optimiser.tune(
                self.params, self.static, state, self.residuals, self.rows, weights,
                self.groups, list(self.problem.conditions))
            params = self.params
            for i in range(self.config.warmup_steps):
                params, state, record = optimiser.step(
                    params, self.static, state, self.residuals, self.rows, weights,
                    self.groups, self.config.target_rho)
                if i == 0 and self.config.weights_start_balanced:
                    self.start_weights = [np.asarray(w) for w in balance(
                        weights, record["losses_before"], record["energies"], self.shares(),
                        self.fixed, 1.0, self.config.weight_balance)]
                    weights = self.weights()
        self.run.save()
        say(f"Compiled in {time.perf_counter() - start:.0f} s")

    def solve(self, index):
        """Solve subdomain index: one run of DSGNAR, then the hand-over to the next."""
        config, optimiser, run = self.config, self.optimiser, self.run
        t0, t1 = self.subdomains[index]
        if index > 0:
            self.rows, self.groups = self.sample(index)
        self.key, state_key = jax.random.split(self.key)
        state, weights, stages = optimiser.init(state_key), self.weights(), Stages(config)
        optimiser.q_needed, optimiser.dense_streak = None, 0
        self.begun = self.seconds

        shares = self.shares()

        while stages.exit is None:
            if terminated:
                raise SystemExit(128 + terminated[0])
            clock = time.perf_counter()
            stage, target = stages.stage, stages.target()
            taken = len(stages.lams)
            if config.refresh_every and taken and taken % config.refresh_every == 0:
                self.rows, self.groups = self.sample(index)
                shares = self.shares()
            self.params, state, record = optimiser.step(
                self.params, self.static, state, self.residuals, self.rows, weights,
                self.groups, target)
            used = weights

            # Balance the conditions for the next iteration
            first = not stages.lams and config.weights_start_balanced
            weights = tuple(jnp.asarray(w) for w in balance(
                weights, record["losses"], record["energies"], shares, self.fixed,
                1.0 if first else config.alpha, config.weight_balance))
            stages.update(state, record)
            self.iteration += 1
            self.seconds += time.perf_counter() - clock
            self.record(index, stages, stage, target, used, record)

        network = eqx.combine(self.params, self.static)
        error, absolute = self.reference.errors(run.subdomains + [(t0, t1, network)])
        run.subdomain(t0, t1, network, iterations=len(stages.lams), exit=stages.exit,
                      stage_2_at=stages.switched_at,
                      seconds=self.seconds, wall=time.perf_counter() - self.started,
                      lam_min=min(stages.lams), loss=stages.losses[-1],
                      weights=flatten(weights), error=error, absolute_error=absolute)
        say(self.progress(index, stages, error, stages.exit))

        # The next subdomain starts from this network, as the same function of
        # time on the next interval, plus a small fresh network
        if index + 1 < len(self.subdomains):
            self.key, network_key = jax.random.split(self.key)
            interval = self.subdomains[index + 1]
            network = perturb(on_subdomain(network, *interval, keep_function=True),
                              on_subdomain(config.network(network_key), *interval),
                              config.subdomain_perturb)
            self.params, self.static = eqx.partition(network, is_parameter)

    def progress(self, index, stages, error, status):
        """Return one line on a subdomain: where it is, how far, how accurate."""
        t0, t1 = self.subdomains[index]
        where = "" if t0 is None else f"[{t0:g}, {t1:g}]  "
        errors = " ".join(f"{name} {e:.2e}" for name, e in error.items())
        return (f"{where}{len(stages.lams)} iterations  "
                f"{self.seconds - self.begun:.0f} s  "
                f"{f'error {errors}  ' if errors else ''}{status}")

    def record(self, index, stages, stage, target, weights, record):
        """Record one iteration. None of this counts as compute time."""
        config, run, step = self.config, self.run, len(stages.lams)
        t0, t1 = self.subdomains[index]
        solved = run.subdomains + [(t0, t1, eqx.combine(self.params, self.static))]
        levels = int(record["levels"])
        gradients = flatten(record["gradients"])
        line = dict(
            k=self.iteration, subdomain=index, step=step, seconds=self.seconds,
            wall=time.perf_counter() - self.started, stage=stage, target=target,
            **{name: record[name] for name in RECORDED},
            **{f"{phase}_seconds": s for phase, s in record["seconds"].items()},
            trial_radii=record["trial_radii"][:levels],
            trial_rhos=record["trial_rhos"][:levels],
            trial_lams=record["trial_lams"][:levels],
            trial_losses=record["trial_losses"][:levels],
            weights=flatten(weights), losses=flatten(record["losses"]),
            losses_before=flatten(record["losses_before"]),
            energies=flatten(record["energies"]), gradients=gradients,
            gradients_unweighted=gradients / np.maximum(
                flatten(weights), np.finfo(float).tiny))
        switched = stages.switched_at == step
        if step % config.error_every == 0 or step == 1 or switched or stages.exit:
            line["error"], line["absolute_error"] = self.reference.errors(solved)
            say(self.progress(index, stages, line["error"],
                              f"stage {stage}, loss {stages.losses[-1]:.1e}"), final=False)
        run.append("iterations", line)
        if step % config.snapshot_every == 0 or step == 1 or stages.exit:
            run.frame(self.iteration, self.seconds, *self.reference.snapshot(solved))
