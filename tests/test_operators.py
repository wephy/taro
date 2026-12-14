"""Test the derivatives that residuals are written with."""

import jax.numpy as jnp
import numpy as np

import taro  # noqa: F401  (enables double precision)
from taro import diff, grad, grad2, grad_n, jet, laplacian

X = jnp.array([0.3, -0.7, 1.1])


def u(x):
    """A function whose derivatives are known: sin(2 x) exp(y) z^3."""
    return jnp.sin(2.0 * x[0]) * jnp.exp(x[1]) * x[2] ** 3


def test_derivatives_are_those_of_the_function():
    """Along one axis to the third order, and summed over all the axes or some."""
    s, c, e, z = jnp.sin(2.0 * X[0]), jnp.cos(2.0 * X[0]), jnp.exp(X[1]), X[2]
    assert np.isclose(diff(jnp.sin)(X[0]), jnp.cos(X[0]))
    assert np.isclose(grad(u, X, 0), 2.0 * c * e * z ** 3)
    assert np.isclose(grad2(u, X, 0), -4.0 * s * e * z ** 3)
    assert np.isclose(grad_n(u, X, 2, 3), 6.0 * s * e)
    assert np.isclose(laplacian(u, X), (-3.0 * z ** 3 + 6.0 * z) * s * e)
    assert np.isclose(laplacian(u, X, axes=(0, 2)), (-4.0 * z ** 3 + 6.0 * z) * s * e)


def test_a_jet_carries_every_order_of_every_field():
    """One pass gives what the single derivatives give, for each field of a system."""
    fields = lambda x: jnp.stack([u(x), jnp.cos(x[0] * x[1])])
    orders = jet(fields, X, 0, order=3)
    assert len(orders) == 4
    for i in range(2):
        field = lambda x, i=i: fields(x)[i]
        single = [field(X)] + [grad_n(field, X, 0, order) for order in (1, 2, 3)]
        assert np.allclose([order[i] for order in orders], single, rtol=1e-12)
