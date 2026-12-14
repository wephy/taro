"""Implement the statement of a problem.

A problem is a set of conditions on a function u. Each condition is a
residual, which is zero where the condition holds, together with the points
at which it is imposed: a differential equation in the interior of a domain,
a boundary condition on its boundary, data at the points where it was
measured.
"""

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class Condition:
    """Residuals imposed at a set of points.

    residual(u, x) takes the network u and one point x, and returns one
    residual or several: a scalar, an array, or a dictionary of named scalars.
    Each of them is a scalar condition with a weight of its own. A single
    residual is named after the condition, name; one of several is
    name.key, or name.i where the residuals have no keys.

    points is a sampler (key, n, lower, upper) -> (n, dim) over the box with
    corners lower and upper (see sampling.py), or a fixed array of points. A
    fixed array may carry extra columns, such as the data a point is matched
    to, and the residual reads them from x. Each time subdomain imposes the
    rows of a fixed array whose times lie in it.

    Every weight starts at one and is balanced from there
    (Config.fixed_weights holds any that keep a value of their own). With
    time_bins > 1 the points of each time subdomain are split into that many
    intervals of time, and each interval carries its own weights: the scalar
    conditions of interval g are named name[g], or name.key[g].
    """
    residual: Callable
    points: Callable | np.ndarray
    n: int | None = None
    time_bins: int = 1

    def targets(self, x, previous):
        """Return extra columns for the points x: none for a plain condition."""
        return jnp.zeros((x.shape[0], 0), x.dtype)

    def at(self, u, x, dim):
        """Evaluate the residuals at one row x of points and targets."""
        return self.residual(u, x)

    def labels(self, u, x, dim, outputs):
        """Name the residuals at one row x: by their keys, or by number."""
        residuals = self.at(u, x, dim)
        return labels(residuals, list(residuals) if isinstance(residuals, dict) else None)


class Initial(Condition):
    """The state at the start of a time subdomain.

    On the first subdomain the state is state(x), given by the problem. On
    every later subdomain it is read from the network of the subdomain before,
    so that the solution continues across the boundary.

    observe(u, x) is what the two sides are matched on. By default it is u(x).
    A problem of second order in time also observes the time derivative of u.
    Where observe returns a dictionary, its keys name the mismatches, and a
    state that is a dictionary too holds the same keys in the same order. By
    default the mismatches of several outputs are named after the outputs.
    """

    def __init__(self, state, points, n=None, observe=None):
        """Initialise attributes."""
        Condition.__init__(self, None, points, n)
        self.state = state
        self.observes_u = observe is None
        self.observe = observe or (lambda u, x: u(x))
        # Compiled once, for every subdomain's network and every draw of points
        self.observed = jax.jit(lambda u, x: jax.vmap(
            lambda x: vector(self.observe(u, x)))(x))

    def targets(self, x, previous):
        """Return the state at the points x, as extra columns."""
        if previous is None:
            return jax.vmap(lambda x: vector(self.state(x)))(x)
        return self.observed(previous, x)

    def at(self, u, x, dim):
        """Evaluate the mismatch between u and the state at one row x."""
        return vector(self.observe(u, x[:dim])) - x[dim:]

    def labels(self, u, x, dim, outputs):
        """Name the mismatches at one row x: by the keys of what is observed."""
        observed = self.observe(u, x[:dim])
        keys = list(observed) if isinstance(observed, dict) else None
        if keys is None and self.observes_u and len(outputs) > 1:
            keys = list(outputs)
        state = self.state(x[:dim])
        if isinstance(state, dict) and list(state) != keys:
            raise ValueError(f"the state names {list(state)} and what is observed "
                             f"{keys}: they must be the same, in the same order")
        return labels(observed, keys)


@dataclass
class Problem:
    """A set of conditions on a function u of space and, optionally, time.

    space holds the bounds (lower, upper) of each spatial coordinate, and time
    the bounds of time, which is the last input of u. A problem without time
    is steady.

    The error of a solution is measured against exact, a function from a
    point to the values of u there, or against reference, the path of a .npz
    file with arrays "coords" and "solution". Neither plays any part in
    training. Outputs named in gauge are compared up to a constant.
    """
    name: str
    space: tuple
    conditions: dict
    time: tuple | None = None
    outputs: tuple = ("u",)
    exact: Callable | None = None
    reference: str | None = None
    gauge: tuple = ()
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)

    def __post_init__(self):
        """Collect the bounds of every input: space first, then time."""
        bounds = [*self.space] + ([self.time] if self.time else [])
        self.lower, self.upper = np.asarray(bounds, float).T
        if not self.time and any(c.time_bins > 1 for c in self.conditions.values()):
            raise ValueError("time_bins splits a condition in time: the "
                             "problem has none")

    @property
    def dim(self):
        """The number of inputs of u."""
        return len(self.lower)


def vector(residuals):
    """Stack one or several residuals into a vector."""
    if isinstance(residuals, dict):
        residuals = list(residuals.values())
    if isinstance(residuals, (list, tuple)):
        return jnp.stack([jnp.asarray(r).reshape(()) for r in residuals])
    return jnp.asarray(residuals).reshape(-1)


def labels(residuals, keys=None):
    """Label each of the residuals by its key, or by its number among several.

    A single residual without a key has no label: None.
    """
    size = vector(residuals).shape[0]
    if keys is not None and len(keys) == size:
        return [str(key) for key in keys]
    return [None] if size == 1 else [str(i) for i in range(size)]


def names(name, labels, bins=1):
    """Name the scalar conditions of one condition, from the labels of its residuals.

    A residual is name.label, or name where it has no label. Split into bins
    intervals of time, the residuals of interval g are each followed by [g].
    """
    parts = [name if label is None else f"{name}.{label}" for label in labels]
    return parts if bins == 1 else [f"{part}[{g}]" for g in range(bins) for part in parts]
