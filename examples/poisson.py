"""Solve the Poisson equation on the unit square.

    -u_xx - u_yy = 2 pi^2 sin(pi x) sin(pi y),    u = 0 on the boundary,

whose solution is u = sin(pi x) sin(pi y). A steady problem is one run of the
optimiser, and the error is measured against the exact solution.
"""

import jax.numpy as jnp

import taro
from taro import grad2, sampling

X, Y = 0, 1
PI = jnp.pi


def exact(x):
    """Return the solution at one point."""
    return jnp.sin(PI * x[X]) * jnp.sin(PI * x[Y])


def pde(u, x):
    """Return the residual of the equation at one point."""
    return grad2(u, x, X) + grad2(u, x, Y) + 2 * PI ** 2 * exact(x)


problem = taro.Problem(
    name="poisson",
    space=[(0.0, 1.0), (0.0, 1.0)],
    conditions={
        "pde": taro.Condition(pde, sampling.interior, n=2 ** 14),
        "bc": taro.Condition(lambda u, x: u(x), sampling.boundary, n=2 ** 12),
    },
    exact=exact,
)

config = taro.Config(
    network=lambda key: taro.SineNetwork(key, problem, hidden=(50,) * 4),
)

if __name__ == "__main__":
    run = taro.train(problem, config, view=True)
    print(run.info["subdomains"][-1]["error"])
