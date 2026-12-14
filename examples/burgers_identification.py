"""Identify the coefficients of the Burgers equation from data.

    u_t + a u u_x = b u_xx,

with a and b unknown. The data are values of the solution for a = 1 and
b = 0.01, at scattered points. No initial or boundary condition is given. The
coefficients are parameters of the network, trained with it: an inverse
problem is stated and solved in the same way as a forward one.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import taro
from taro import grad, grad2, sampling

X, T = 0, 1


class Identified(eqx.Module):
    """The solution u, with the two unknown coefficients of its equation."""
    u: taro.SineNetwork
    theta: jax.Array

    def __call__(self, x):
        """Evaluate the solution at one point."""
        return self.u(x)

    def coefficients(self):
        """Return a, and b, which is kept positive."""
        return self.theta[0], jnp.exp(self.theta[1])


def pde(model, x):
    """Return the residual of the equation with the current coefficients."""
    a, b = model.coefficients()
    u = lambda x: model(x)[0]
    return grad(u, x, T) + a * u(x) * grad(u, x, X) - b * grad2(u, x, X)


def data(model, row):
    """Return the mismatch with one measurement, a row (x, t, u)."""
    return model(row[:2])[0] - row[2]


# Measurements: values of the reference solution at some of its points
reference = np.load(Path(__file__).parent / "data" / "burgers.npz")
chosen = np.random.default_rng(0).choice(len(reference["coords"]), 2000, replace=False)
measurements = np.column_stack(
    [reference["coords"][chosen], reference["solution"].reshape(-1)[chosen]])

problem = taro.Problem(
    name="burgers-identification",
    space=[(-1.0, 1.0)],
    time=(0.0, 1.0),
    conditions={
        "pde": taro.Condition(pde, sampling.interior, n=2 ** 15),
        "data": taro.Condition(data, measurements),
    },
    reference=Path(__file__).parent / "data" / "burgers.npz",
)

config = taro.Config(
    network=lambda key: Identified(
        taro.SineNetwork(key, problem, hidden=(50,) * 4, periodic=True),
        jnp.array([0.0, -6.0])),
    residual_sketch=8_000,
    parameter_sketch=4_000,
)

if __name__ == "__main__":
    run = taro.train(problem, config, view=True)
    a, b = run.subdomains[-1][2].coefficients()
    print(f"a = {a:.12f} (1), b = {b:.12f} (0.01)")
