"""Implement derivatives for writing residuals.

A residual acts on one point x, a vector of coordinates, and u is a function
of that vector: the network, whose value has one entry for each output, or
one output of it, such as lambda x: u(x)[0]. The derivatives then read like
the mathematics:

    u_t  = grad(u, x, 1)
    u_xx = grad2(u, x, 0)

All of them use forward mode, which composes cheaply to high order.
"""

import jax
import jax.numpy as jnp


def diff(f):
    """Return the derivative of a function of one variable."""
    return lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))[1]


def grad_n(u, x, axis, order):
    """Return the derivative of u of the given order along one axis."""
    along = lambda xi: u(x.at[axis].set(xi))
    for _ in range(order):
        along = diff(along)
    return along(x[axis])


def grad(u, x, axis):
    """Return the first derivative of u along one axis."""
    return grad_n(u, x, axis, 1)


def grad2(u, x, axis):
    """Return the second derivative of u along one axis."""
    return grad_n(u, x, axis, 2)


def jet(u, x, axis, order=2):
    """Return u and its derivatives up to the given order along one axis.

    The helpers above each evaluate u from scratch. This carries every order
    through one pass, and u may return a vector, so a system gets the
    derivatives of every field at once. It is the cheaper choice whenever a
    residual needs more than one derivative along an axis.
    """
    direction = jnp.zeros_like(x).at[axis].set(1.0)
    tower = lambda x: (u(x),)
    for _ in range(order):
        def tower(x, inner=tower):
            values, tangents = jax.jvp(inner, (x,), (direction,))
            return (*values, tangents[-1])
    return tower(x)


def laplacian(u, x, axes=None):
    """Return the sum of the second derivatives of u over the given axes.

    Without axes, the sum is over every coordinate. A network that has a
    Laplacian of its own, as the separable network does, is asked for it.
    """
    if hasattr(u, "laplacian"):
        return u.laplacian(x, axes)
    basis = jnp.eye(x.shape[0], dtype=x.dtype)
    basis = basis if axes is None else basis[jnp.asarray(axes)]

    def second(direction):
        """Return the second derivative of u along one direction."""
        first = lambda x: jax.jvp(u, (x,), (direction,))[1]
        return jax.jvp(first, (x,), (direction,))[1]

    return jnp.sum(jax.vmap(second)(basis), axis=0)
