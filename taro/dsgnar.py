"""Implement the DSGNAR optimiser.

DSGNAR is a doubly sketched Gauss–Newton optimiser with a novel step selection procedure,
for nonlinear least-squares problems. One iteration has three phases:

1. build the sketched model of the residuals (model.py);
2. factorise the sketched Jacobian (factorise.py);
3. search for the step whose ratio meets the target, and take it (search.py).

Each phase is compiled once, and timed on its own.
"""

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from . import factorise as fc
from .batching import largest_batch, out_of_memory
from .model import build, residuals_at
from .search import search

# Iterations for which the dense decomposition is kept before the truncated
# one is tried again
DENSE_RECHECK = 20


class State(NamedTuple):
    """What one iteration hands to the next."""
    radius: jax.Array   # centre of the next search: the length of the last accepted step
    lam: jax.Array      # its regularisation
    key: jax.Array      # random key, from which every sketch is drawn


def trial_residuals(params, static, residual, rows, steps, *, batch_size):
    """Evaluate one batch of trial steps, to measure the memory it needs."""
    theta, unflatten = ravel_pytree(params)
    return residuals_at(steps, theta, unflatten, static, residual, rows, batch_size)


class DSGNAR:
    """The DSGNAR optimiser, one iteration at a time."""

    def __init__(self, config, parameter_sketch, residual_sketch, max_radius):
        """Compile the phases of an iteration for the settings in config."""
        self.config = config
        self.sketch = dict(parameter_sketch=parameter_sketch,
                           residual_sketch=residual_sketch,
                           n_hashes=config.n_hashes)
        self.search_settings = dict(
            n_hashes=config.n_hashes, n_probes=config.n_probes,
            telescope_levels=config.telescope_levels,
            window_scale=config.window_scale, min_radius=config.min_radius,
            max_radius=max_radius, newton_iters=config.newton_iters,
            geodesic=config.geodesic, geodesic_h=config.geodesic_h,
            geodesic_min_displacement=config.geodesic_min_displacement,
            geodesic_cap=config.geodesic_cap,
            geodesic_pred_floor=config.geodesic_pred_floor)
        self.batch_sizes = self.trial_sizes = None

        # The truncation size the last iteration needed, and for how many
        # iterations the dense decomposition has stood in for the truncated one
        self.q_needed = None
        self.dense_streak = 0

        self.build = jax.jit(build, static_argnums=(3,), static_argnames=(
            *self.sketch, "batch_sizes"))
        self.search = jax.jit(search, static_argnums=(6,), static_argnames=(
            *self.search_settings, "batch_sizes", "trial_sizes"))
        self.trial = jax.jit(trial_residuals, static_argnums=(2,),
                             static_argnames=("batch_size",))

    def init(self, key):
        """Return the state of a fresh run."""
        real = jnp.result_type(float)
        return State(radius=jnp.asarray(self.config.initial_radius, real),
                     lam=jnp.asarray(1.0, real), key=key)

    def tune(self, params, static, state, residuals, rows, weights, groups, names):
        """Choose the batch sizes of the build and of the trial steps.

        Each condition is tuned alone, and the build sizes are then reduced
        together until the whole build fits. A search shares the device with
        the model and its factorisation, so the trial steps are tuned with
        arrays of those sizes in memory.
        """
        size = self.config.batch_size
        fixed = [size.get(name, "auto") if isinstance(size, dict) else size
                 for name in names]
        fixed = [None if b == "auto" else b for b in fixed]
        theta, _ = ravel_pytree(params)
        steps = jnp.zeros((self.config.n_probes, theta.shape[0]), theta.dtype)

        def build_trial(i):
            """Return the build of condition i alone, as a function of its batch."""
            return lambda b: (
                self.build, (params, static, state.key, residuals[i:i + 1],
                             (rows[i][:b],), weights[i:i + 1],
                             (None if groups[i] is None else groups[i][:b],)),
                dict(self.sketch, batch_sizes=(b,)))

        def step_trial(i):
            """Return one batch of trial steps of condition i, likewise."""
            return lambda b: (
                self.trial, (params, static, residuals[i], rows[i][:b], steps),
                dict(batch_size=b))

        n = [x.shape[0] for x in rows]
        for name, points, b in zip(names, n, fixed):
            if b and points % b:
                raise ValueError(f"batch_size {b} does not divide the {points} points of {name}")
        build_sizes = [b or largest_batch(n[i], build_trial(i))
                       for i, b in enumerate(fixed)]
        while True:
            try:
                model = jax.block_until_ready(self.build(
                    params, static, state.key, residuals, rows, weights, groups,
                    **self.sketch, batch_sizes=tuple(build_sizes)))
                break
            except Exception as error:
                # Each to the next size down that divides its points
                smaller = [b if fixed[i] else max(d for d in range(1, max(b, 2)) if n[i] % d == 0)
                           for i, b in enumerate(build_sizes)]
                if not out_of_memory(error) or smaller == build_sizes:
                    raise
                jax.clear_caches()
                build_sizes = smaller

        rows_kept, columns = model.J.shape
        held = model, jnp.zeros((rows_kept, columns)), jnp.zeros((columns, columns))
        trial_sizes = [b or largest_batch(n[i], step_trial(i))
                       for i, b in enumerate(fixed)]
        del held
        self.batch_sizes, self.trial_sizes = tuple(build_sizes), tuple(trial_sizes)
        return dict(zip(names, zip(build_sizes, trial_sizes)))

    def factorise(self, model, lam_ref, key):
        """Factorise the sketched Jacobian for steps down to lam_ref.

        Returns the factorisation, and the truncation size q with what is
        known of it: whether the truncated step passed its test, and its
        fidelity to the model, where either was measured. The dense
        decomposition is used when it is asked for, when q is close to the
        size of the sketch, and when the truncated step fails its test or is
        not faithful to the model.
        """
        config, full = self.config, min(model.J.shape)
        dense = dict(q=full, q_needed=self.q_needed or full, passed=None,
                     fidelity=None, dense=True, lam_ref=float(lam_ref))
        if config.factorisation == "svd":
            return fc.svd(model.J), dense
        near_full = (config.fixed_q is None and self.q_needed is not None
                     and self.q_needed >= config.gk_dense_fraction * full)
        if near_full and self.dense_streak < DENSE_RECHECK:
            self.dense_streak += 1
            return fc.svd(model.J), dense
        self.dense_streak = 0

        factorisation, info = fc.golub_kahan(
            model.J, model.r, lam_ref, key, block=min(config.gk_block, full),
            tol=config.gk_tol, q_start=self.q_needed and self.q_needed // 2,
            fixed_q=config.fixed_q, reuse_factor=config.gk_reuse_factor)
        self.q_needed = info["q_needed"]
        info.update(dense=False, fidelity=None)
        if config.fixed_q is None:
            if info["passed"]:
                info["fidelity"] = float(fc.fidelity(
                    factorisation, model.J, model.r, jnp.asarray(info["lam_ref"])))
            if not info["passed"] or info["fidelity"] > config.gk_fidelity_tol:
                return fc.svd(model.J), dict(info, q=full, q_needed=info["q"],
                                             dense=True)
        return factorisation, info

    def step(self, params, static, state, residuals, rows, weights, groups, target):
        """Take one iteration on the conditions (residuals, rows, groups).

        Returns the new parameters, the new state, and a record of the
        iteration. A rejected iteration returns the parameters unchanged and
        a shorter radius.
        """
        config = self.config
        seconds = dict(build=0.0, factorise=0.0, search=0.0)

        def timed(phase, function, *args, **kwargs):
            """Run one phase to completion on the device, and time it."""
            start = time.perf_counter()
            result = jax.block_until_ready(function(*args, **kwargs))
            seconds[phase] += time.perf_counter() - start
            return result

        model = timed("build", self.build, params, static, state.key, residuals,
                      rows, weights, groups, **self.sketch,
                      batch_sizes=self.batch_sizes)

        def factorise_and_search(lam_ref):
            """Factorise for steps down to lam_ref, then search."""
            factorisation, info = timed(
                "factorise", self.factorise, model, lam_ref,
                jax.random.fold_in(state.key, 0x6B))
            new_params, record = timed(
                "search", self.search, params, static, state.radius, state.lam,
                model, factorisation, residuals, rows, weights, groups, target,
                **self.search_settings, batch_sizes=self.batch_sizes,
                trial_sizes=self.trial_sizes)
            # The smallest lambda of any step the search measured
            return new_params, record, info, min(float(record["lam"]),
                                                 float(record["lam_lowest"]))

        # Test the truncation below the lambdas the search should reach
        new_params, record, info, lowest = factorise_and_search(
            float(state.lam) / config.gk_lambda_margin)

        # A step below the lambda that was tested was judged by a model that is
        # not faithful there: test a decade below it, and search again. Only a
        # search that reaches further than every one before it can ask for
        # this again, and a search has one reach for each of its levels.
        searches = 1
        while (config.fixed_q is None and not info["dense"] and lowest < info["lam_ref"]
               and searches <= config.telescope_levels):
            new_params, record, info, lowest = factorise_and_search(lowest / 10.0)
            searches += 1

        state = State(radius=record["radius"], lam=record["lam"], key=model.key)
        record = dict(record, losses_before=model.losses,
                      energies=model.energies, gradients=model.gradients,
                      gradient=model.gradient, gradient_unweighted=model.unweighted,
                      q=info["q"], q_needed=info["q_needed"], dense=info["dense"],
                      passed=info["passed"], fidelity=info["fidelity"],
                      lam_tested=info["lam_ref"], searches=searches,
                      seconds=seconds)
        return new_params, state, record
