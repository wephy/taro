"""Implement the sketched model of the residuals.

The objective is the weighted mean squared residual of every condition,

    L(theta) = 1/2 sum_m w_m mean_i r_m(theta, x_i)^2 = 1/2 |r(theta)|^2,

where the factor sqrt(w_m / n) is absorbed into each row of r. Around the
current parameters DSGNAR models r by r~ + J~ y, with J~ = S_r J S_p and
r~ = S_r r. The Jacobian J is never held in memory. Every point is
differentiated on its own, a batch of points is sketched on the right as soon
as it exists, and the CountSketch accumulates the batches.

A condition here is a residual function with its rows of points. The function
returns d residuals per row, and each of the d is a scalar condition with a
weight of its own. The rows may also be split into groups, and each group
then carries its own d weights.
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from . import sketch as sk


class Model(NamedTuple):
    """The sketched model at the current parameters."""
    J: jax.Array        # sketched Jacobian J~, (residual_sketch, parameter_sketch)
    r: jax.Array        # sketched residual r~, (residual_sketch,)
    loss: jax.Array     # the objective L
    losses: tuple       # per condition, mean squared residuals L_m, (groups, d)
    energies: tuple     # per condition, mean squared Jacobian rows E_m
    gradients: tuple    # per condition, norms of the gradients of w_m L_m / 2
    gradient: jax.Array     # norm of their sum, the gradient of L
    unweighted: jax.Array   # the same norm with every weight set to one
    sketch: tuple       # the parameter sketch S_p
    keys: tuple         # per condition, the key that replays S_r
    key: jax.Array      # the key for the next iteration


def row_weights(weights, groups):
    """Return the weights of each row: (d,) without groups, else (n, d)."""
    return weights[0] if groups is None else weights[groups]


def group_means(values, groups, n_groups):
    """Average per-row values of shape (n, d) over the rows of each group."""
    if groups is None:
        return jnp.mean(values, axis=0)[None]
    sums = jax.ops.segment_sum(values, groups, n_groups)
    counts = jax.ops.segment_sum(jnp.ones(values.shape[:1]), groups, n_groups)
    return sums / jnp.maximum(counts, 1.0)[:, None]


def point_jacobian(theta, unflatten, static, residual, row):
    """Return a function giving the weighted Jacobian of one row of points.

    The weight rides inside the differentiated function, so the Jacobian
    leaves automatic differentiation already weighted. Reverse mode is used
    unless there are fewer parameters than residuals.
    """
    def at(theta, x):
        """Evaluate the residuals of one row at the parameters theta."""
        return residual(eqx.combine(unflatten(theta), static), x).reshape(-1)

    d = jax.eval_shape(at, theta, row).shape[0]
    jacobian = jax.jacfwd if theta.shape[0] <= d else jax.jacrev

    def one(x, sqrt_w):
        """Return the weighted Jacobian and the residuals of one row."""
        def weighted(theta):
            r = at(theta, x)
            return r * sqrt_w, r
        return jacobian(weighted, has_aux=True)(theta)

    return one


def sketch_condition(theta, unflatten, static, residual, rows, weights, groups,
                     key, sketch, residual_sketch, n_hashes, batch_size):
    """Accumulate the sketched Jacobian and residual of one condition."""
    n = rows.shape[0]
    n_groups, d = weights.shape
    one = point_jacobian(theta, unflatten, static, residual, rows[0])
    sqrt_w = jnp.sqrt(weights)

    def one_batch(carry, batch):
        """Differentiate, sketch and accumulate one batch of rows."""
        J_acc, r_acc, g_acc, key = carry
        x, group = batch
        key, batch_key = jax.random.split(key)
        w = row_weights(sqrt_w, group)

        # Differentiate each point, then sketch the parameters of the batch
        J, r = jax.vmap(one, in_axes=(0, None if group is None else 0))(x, w)
        J = sk.sketch_parameters(J.reshape(-1, theta.shape[0]), sketch)
        r_w = (r * w).reshape(-1)

        # Sketch the residual rows of the batch, or keep every one of them
        kept = () if n_hashes else (J, r_w)
        if n_hashes:
            r_sketch, J_sketch = sk.count_sketch(batch_key, residual_sketch,
                                                 n_hashes, r_w, J)
            J_acc, r_acc = J_acc + J_sketch, r_acc + r_sketch

        # Unweighted energy of each Jacobian row, and each condition's gradient
        energy = jnp.sum(J ** 2, axis=1).reshape(-1, d) / jnp.maximum(
            w ** 2, jnp.finfo(r.dtype).tiny)
        member = (jnp.ones((x.shape[0], 1), r.dtype) if group is None
                  else jax.nn.one_hot(group, n_groups, dtype=r.dtype))
        gradient = jnp.einsum("ng,ndp,nd->gdp", member,
                              J.reshape(x.shape[0], d, -1), r * w)
        return (J_acc, r_acc, g_acc + gradient, key), (r, energy, *kept)

    key, replay_key = jax.random.split(key)
    parameter_sketch = sketch[2].shape[0]
    batches = (rows.reshape(n // batch_size, batch_size, -1),
               None if groups is None else groups.reshape(-1, batch_size))
    sketched = residual_sketch if n_hashes else 0
    start = (jnp.zeros((sketched, parameter_sketch), theta.dtype),
             jnp.zeros((sketched,), theta.dtype),
             jnp.zeros((n_groups, d, parameter_sketch), theta.dtype),
             replay_key)
    (J, r, gradient, _), (residuals, energy, *kept) = jax.lax.scan(
        one_batch, start, batches)
    if not n_hashes:
        J, r = kept[0].reshape(n * d, parameter_sketch), kept[1].reshape(n * d)

    # Each condition is a mean over its points, so its rows carry 1 / sqrt(n)
    residuals = residuals.reshape(n, d)
    return dict(
        J=J / jnp.sqrt(n), r=r / jnp.sqrt(n), key=replay_key,
        loss=0.5 * jnp.sum(residuals ** 2 * row_weights(weights, groups)) / n,
        losses=group_means(residuals ** 2, groups, n_groups),
        energies=group_means(energy.reshape(n, d), groups, n_groups),
        gradients=jnp.linalg.norm(gradient, axis=-1) / n,
        gradient=jnp.sum(gradient, axis=(0, 1)) / n,
        unweighted=jnp.sum(gradient / jnp.maximum(
            weights, jnp.finfo(theta.dtype).tiny)[..., None], axis=(0, 1)) / n)


def build(params, static, key, residuals, rows, weights, groups, *,
          residual_sketch, parameter_sketch, n_hashes, batch_sizes):
    """Build the sketched model of every condition at the current parameters."""
    theta, unflatten = ravel_pytree(params)
    next_key, key = jax.random.split(key)
    key, sketch_key = jax.random.split(key)
    sketch = sk.srct(sketch_key, theta.shape[0], parameter_sketch, theta.dtype)

    parts = []
    for residual, x, w, group, batch_size in zip(residuals, rows, weights, groups,
                                                 batch_sizes):
        key, condition_key = jax.random.split(key)
        parts.append(sketch_condition(
            theta, unflatten, static, residual, x, w.astype(theta.dtype), group,
            condition_key, sketch, residual_sketch, n_hashes, batch_size))

    # Sketched conditions share the rows, and kept ones each have their own
    join = sum if n_hashes else jnp.concatenate
    return Model(
        J=join([part["J"] for part in parts]),
        r=join([part["r"] for part in parts]),
        loss=sum(part["loss"] for part in parts),
        losses=tuple(part["losses"] for part in parts),
        energies=tuple(part["energies"] for part in parts),
        gradients=tuple(part["gradients"] for part in parts),
        gradient=jnp.linalg.norm(sum(part["gradient"] for part in parts)),
        unweighted=jnp.linalg.norm(sum(part["unweighted"] for part in parts)),
        sketch=sketch,
        keys=tuple(part["key"] for part in parts),
        key=next_key)


def residuals_at(steps, theta, unflatten, static, residual, rows, batch_size):
    """Return the residuals of one condition at theta + step, for every step.

    The result has shape (n_steps, n, d).
    """
    def one_batch(x):
        """Evaluate one batch of rows at every step."""
        def at(step):
            model = eqx.combine(unflatten(theta + step), static)
            return jax.vmap(lambda row: residual(model, row).reshape(-1))(x)
        return jax.vmap(at)(steps)

    r = jax.lax.map(one_batch, rows.reshape(-1, batch_size, rows.shape[1]))
    return jnp.moveaxis(r, 1, 0).reshape(steps.shape[0], rows.shape[0], -1)


def measure(steps, theta, unflatten, static, residuals, rows, weights, groups,
            batch_sizes, replay=None):
    """Measure the objective at theta + step, for every step.

    Returns the objective and the mean squared residuals of every condition.
    With replay = (model, n_hashes, build batch sizes), the weighted residuals
    are also sketched through the S_r of that model.
    """
    loss, losses, sketched = 0.0, [], []
    for i, (residual, x, w, group, batch_size) in enumerate(
            zip(residuals, rows, weights, groups, batch_sizes)):
        n, d = x.shape[0], w.shape[1]
        r = residuals_at(steps, theta, unflatten, static, residual, x, batch_size)
        w_rows = row_weights(w.astype(theta.dtype), group)
        loss += 0.5 * jnp.sum(r ** 2 * w_rows, axis=(1, 2)) / n
        losses.append(jax.vmap(
            lambda r2: group_means(r2, group, w.shape[0]))(r ** 2))
        if replay is not None:
            model, n_hashes, build_sizes = replay
            r_w = (r * jnp.sqrt(w_rows)).reshape(steps.shape[0], -1) / jnp.sqrt(n)
            sketched.append(r_w if not n_hashes else jax.vmap(
                lambda r_w: sk.sketch_residual(
                    model.keys[i], model.r.shape[0], n_hashes, r_w,
                    build_sizes[i] * d))(r_w))
    if replay is None:
        return loss, losses, None
    return loss, losses, (sum(sketched) if replay[1] else
                          jnp.concatenate(sketched, axis=1))
