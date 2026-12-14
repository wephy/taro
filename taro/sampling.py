"""Implement samplers of points for the common domains.

A sampler draws n points from the box with corners lower and upper. For a
time-dependent problem the last coordinate is time, and the box is that of one
time subdomain. A domain that is not a box needs a sampler of its own, with
the same signature.
"""

import jax
import jax.numpy as jnp


def interior(key, n, lower, upper):
    """Draw points uniformly from the box."""
    return jax.random.uniform(key, (n, len(lower)), minval=lower, maxval=upper)


def initial(key, n, lower, upper):
    """Draw points uniformly in space, at the start of the time interval."""
    return interior(key, n, lower, upper).at[:, -1].set(lower[-1])


def initial_line(key, n, lower, upper):
    """Place evenly spaced points on a 1D interval, at the start of time."""
    x = jnp.linspace(lower[0], upper[0], n, endpoint=False)
    return jnp.stack([x, jnp.full((n,), lower[-1])], axis=1)


def boundary(key, n, lower, upper):
    """Draw points uniformly on the faces of the box, for a steady problem."""
    k_point, k_axis, k_side = jax.random.split(key, 3)
    x = interior(k_point, n, lower, upper)
    axis = jax.random.randint(k_axis, (n,), 0, len(lower))
    side = jax.random.bernoulli(k_side, shape=(n,))
    face = jnp.where(side, jnp.asarray(upper)[axis], jnp.asarray(lower)[axis])
    return x.at[jnp.arange(n), axis].set(face)


def spatial_boundary(key, n, lower, upper):
    """Draw points on the faces of the box in space, uniformly in time."""
    k_space, k_time = jax.random.split(key)
    x = boundary(k_space, n, lower[:-1], upper[:-1])
    t = jax.random.uniform(k_time, (n, 1), minval=lower[-1], maxval=upper[-1])
    return jnp.concatenate([x, t], axis=1)
