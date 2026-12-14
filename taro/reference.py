"""Implement the measurement of a solution.

The error of a network is measured against an exact solution, or against a
reference solution stored on a set of points. Neither is ever used in
training. A network is also evaluated on a plot grid: a plane through the
domain spanned by two of its inputs.
"""

import jax
import jax.numpy as jnp
import numpy as np

# Points on which an exact solution is compared, and the plot grid per axis
N_TEST = 2 ** 14
N_GRID = 128


@jax.jit
def evaluate(network, x):
    """Evaluate a network at the points x, of shape (n, dim)."""
    return jax.vmap(network)(x)


# A time this far above the end of the last subdomain still belongs to it:
# subdomain ends and reference times are computed separately and can differ by
# a rounding error.
END_TOLERANCE = 1e-8


def predict(subdomains, x, kept=None, chunk=2 ** 15):
    """Evaluate the solution at the points x, each in the subdomain of its time.

    subdomains holds (t0, t1, network) for each time subdomain solved so far,
    or one (None, None, network) for a steady problem. Points beyond the last
    subdomain are NaN.

    Every subdomain but the last is finished. kept is a dictionary that the
    caller holds for these points: what a finished subdomain gives there is
    put in it, and is not evaluated again.
    """
    kept = {} if kept is None else kept
    t = x[:, -1]

    def values(i, rows):
        """Evaluate subdomain i at some of the points: once only, if it is finished."""
        if i in kept:
            return kept[i]
        found = np.concatenate([
            np.asarray(evaluate(subdomains[i][2], jnp.asarray(x[rows[start:start + chunk]])))
            for start in range(0, len(rows), chunk)])
        if i < len(subdomains) - 1:
            kept[i] = found
        return found

    outputs = evaluate(subdomains[0][2], jnp.asarray(x[:1])).shape[1]
    out = np.full((len(x), outputs), np.nan)
    for i, (t0, t1, _) in enumerate(subdomains):
        last = i == len(subdomains) - 1
        inside = (np.ones(len(x), bool) if t0 is None else
                  (t >= t0) & (t <= t1 + END_TOLERANCE if last else t < t1))
        rows = np.flatnonzero(inside)
        if len(rows):
            out[rows] = values(i, rows)
    return out


class Reference:
    """What a solution is measured against, and where it is plotted.

    A reference file is a .npz with the arrays "coords" and "solution". It
    may also hold a plot grid, "plot_x0" and "plot_x1", the solution on it,
    "plot_<output>", the names "plot_axes" of the two inputs plotted, and
    "slice_val", the value at which every other input is held.
    """

    def __init__(self, problem):
        """Collect the test points and the plot grid of a problem."""
        self.problem = problem
        # What finished subdomains give at the test points, and on the plot grid
        self.at_points, self.on_grid = {}, {}
        lower, upper, dim = problem.lower, problem.upper, problem.dim
        file = dict(np.load(problem.reference)) if problem.reference else {}

        # Test points, and the solution there
        self.x = self.u = None
        if "coords" in file:
            self.x = np.asarray(file["coords"], float)
            self.u = np.asarray(file["solution"], float).reshape(len(self.x), -1)
        elif problem.exact is not None:
            self.x = np.random.default_rng(0).uniform(lower, upper, (N_TEST, dim))
            self.u = self.exact(self.x)
        if self.u is not None and self.u.shape[1] > len(problem.outputs):
            raise ValueError(
                f"the solution to compare with has {self.u.shape[1]} outputs, "
                f"and the problem names {len(problem.outputs)}: {problem.outputs}")

        # The plot is of the first input against the second. With one space
        # dimension the second is time; with more, time is held at the end
        # of the time solved so far.
        timed = problem.time is not None
        self.against_time = timed and dim <= 2
        if "plot_axes" in file:
            self.against_time = str(file["plot_axes"][1]) == "t"
        self.at_end = timed and not self.against_time
        self.axes = (0, dim - 1 if self.against_time else min(1, dim - 1))
        if "plot_x0" in file:
            self.grid = (file["plot_x0"], file["plot_x1"])
        else:
            self.grid = tuple(np.linspace(lower[a], upper[a], N_GRID)
                              for a in self.axes)
        if dim == 1:
            self.grid = (np.zeros(1), self.grid[1])

        # Inputs that are not plotted are held at the middle of their range
        self.held = 0.5 * (lower + upper)
        if "slice_val" in file:
            self.held[:] = float(file["slice_val"])
        self.plotted = None
        if all(f"plot_{name}" in file for name in problem.outputs):
            self.plotted = np.stack([file[f"plot_{name}"] for name in problem.outputs])
        # An exact solution is evaluated once on a grid that does not move
        self.shape = (-1, len(self.grid[0]), len(self.grid[1]))
        if problem.exact is not None and not self.at_end:
            self.plotted = self.exact(self.grid_points()).T.reshape(self.shape)

    def exact(self, x):
        """Evaluate the exact solution of the problem at the points x."""
        u = jax.vmap(lambda x: jnp.asarray(self.problem.exact(x)).reshape(-1))
        return np.asarray(u(jnp.asarray(x)))

    def grid_points(self, t=None):
        """Return the points of the plot grid, of shape (n0 * n1, dim)."""
        x0, x1 = np.meshgrid(*self.grid, indexing="ij")
        x = np.tile(self.held, (x0.size, 1))
        x[:, self.axes[0]] = x0.ravel()
        x[:, self.axes[1]] = x1.ravel()
        if t is not None:
            x[:, -1] = t
        return x

    def snapshot(self, subdomains):
        """Return the solution and the truth on the plot grid.

        Both have shape (outputs, n0, n1). The truth is None when it is not
        known on the grid. Where it is known, an output in the gauge of the
        problem is moved by a constant onto it.
        """
        if self.at_end:
            # A grid held at the end of the time solved moves with each subdomain
            x, kept, truth = self.grid_points(subdomains[-1][1]), None, None
            if self.problem.exact is not None:
                truth = self.exact(x).T.reshape(self.shape)
        else:
            x, kept, truth = self.grid_points(), self.on_grid, self.plotted
        solution = predict(subdomains, x, kept).T.reshape(self.shape)
        # An output in the gauge is shown with the constant of the truth
        for i, name in enumerate(self.problem.outputs[:len(truth) if truth is not None else 0]):
            if name in self.problem.gauge:
                solution[i] -= np.nanmean(solution[i] - truth[i])
        return solution, truth

    def errors(self, subdomains):
        """Return the relative and the absolute error of each output.

        The absolute error is the root mean square of the difference over the
        test points in the time solved, and the relative error is its ratio to
        that of the solution. An output that is zero there has an absolute
        error only. An output in the gauge of the problem is compared after
        its mean is removed.
        """
        if self.x is None:
            return {}, {}
        solved = slice(None)
        if self.problem.time is not None:
            solved = self.x[:, -1] <= subdomains[-1][1] + END_TOLERANCE
        u = self.u[solved]
        v = predict(subdomains, self.x, self.at_points)[solved]
        relative, absolute = {}, {}
        for i, name in enumerate(self.problem.outputs[:u.shape[1]]):
            truth, found = u[:, i], v[:, i]
            if name in self.problem.gauge:
                truth, found = truth - truth.mean(), found - found.mean()
            absolute[name] = float(np.sqrt(np.mean((found - truth) ** 2)))
            scale = float(np.sqrt(np.mean(truth ** 2)))
            if scale > 0:
                relative[name] = absolute[name] / scale
        return relative, absolute
