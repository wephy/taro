"""Solve the Poisson equation in five dimensions with a separable network.

    -Laplace(u) = pi^2 sum_i cos(pi x_i) on [0, 1]^5,    u given on the boundary,

whose solution is u = sum_i cos(pi x_i). The network has one branch for each
dimension, and its Laplacian is exact at the cost of one pass over them.
"""

import jax.numpy as jnp

import taro
from taro import laplacian, sampling

PI = jnp.pi


def exact(x):
    """Return the solution at one point."""
    return jnp.sum(jnp.cos(PI * x))


def pde(u, x):
    """Return the residual of the equation at one point."""
    return -laplacian(u, x) - PI ** 2 * exact(x)


problem = taro.Problem(
    name="poisson-5d",
    space=[(0.0, 1.0)] * 5,
    conditions={
        "pde": taro.Condition(pde, sampling.interior, n=2 ** 16),
        "bc": taro.Condition(lambda u, x: u(x) - exact(x), sampling.boundary,
                             n=2 ** 14),
    },
    exact=exact,
)

config = taro.Config(
    network=lambda key: taro.SeparableNetwork(
        key, problem, rank=60, hidden=(40,) * 4, head=(40, 40)),
    residual_sketch=15_000, parameter_sketch=10_000,
)

if __name__ == "__main__":
    run = taro.train(problem, config, view=True)
    print(run.info["subdomains"][-1]["error"])
