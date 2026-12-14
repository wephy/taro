"""Solve the viscous Burgers equation.

    u_t + u u_x = nu u_xx,    u(x, 0) = -sin(pi x),

on the periodic interval [-1, 1] up to time 1. The solution steepens into a
thin layer at x = 0. The error is measured against the exact solution, which
the Cole-Hopf transform gives as a ratio of two integrals (data/burgers.npz).
"""

from pathlib import Path

import jax.numpy as jnp

import taro
from taro import grad, grad2, sampling

X, T = 0, 1
NU = 0.01


def pde(u, x):
    """Return the residual of the equation at one point."""
    return grad(u, x, T) + u(x) * grad(u, x, X) - NU * grad2(u, x, X)


problem = taro.Problem(
    name="burgers",
    space=[(-1.0, 1.0)],
    time=(0.0, 1.0),
    conditions={
        "pde": taro.Condition(pde, sampling.interior, n=2 ** 15),
        "ic": taro.Initial(lambda x: -jnp.sin(jnp.pi * x[X]),
                           sampling.initial_line, n=2 ** 14),
    },
    reference=Path(__file__).parent / "data" / "burgers.npz",
)

config = taro.Config(
    network=lambda key: taro.SineNetwork(key, problem, hidden=(50,) * 4, periodic=True),
)

if __name__ == "__main__":
    run = taro.train(problem, config, view=True)
    print(run.info["subdomains"][-1]["error"])
