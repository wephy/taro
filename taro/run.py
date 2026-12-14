"""Implement the record of a run.

A run lives in one directory:

    run.json               the problem, the settings and the state of the run
    iterations.jsonl       one line per iteration: every quantity of the optimiser
    frames.jsonl           one line per snapshot of the solution on the plot grid
    frames/                the snapshots, as raw arrays
    subdomain-000.eqx ...  the network of each time subdomain

Lines are appended as the run goes, so a run can be followed while it trains
and examined after it ends (see viewer/).
"""

import json
import math
import time
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from .config import defaults
from .reference import predict


def plain(value):
    """Convert a value to what JSON can hold. Values not finite become null."""
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        return plain(np.asarray(value).tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Run:
    """A run: its settings, its history and its networks."""

    def __init__(self, path):
        """Open the run in the directory path."""
        self.path = Path(path)
        self.info = {}
        self.subdomains = []
        self.truth = self.truth_file = None

    @classmethod
    def start(cls, path, problem, config, **info):
        """Create the directory of a new run, and write what is known of it."""
        run = cls(path)
        if (run.path / "run.json").exists():
            raise FileExistsError(f"{run.path} already holds a run")
        (run.path / "frames").mkdir(parents=True, exist_ok=True)
        for name in ("iterations.jsonl", "frames.jsonl"):
            (run.path / name).write_text("")
        settings = config.settings()
        run.info = dict(
            name=problem.name, status="running", started=time.strftime("%F %T"),
            inputs=problem.dim, outputs=list(problem.outputs),
            lower=problem.lower, upper=problem.upper, timed=problem.time is not None,
            settings=settings,
            changed={key: value for key, value in settings.items()
                     if value != defaults()[key]},
            device=jax.devices()[0].device_kind, jax=jax.__version__,
            subdomains=[], **info)
        run.save()
        return run

    def save(self):
        """Write run.json, in one move: a page that follows the run may be reading it."""
        part = self.path / "run.json.part"
        part.write_text(json.dumps(plain(self.info), indent=1))
        part.replace(self.path / "run.json")

    def append(self, name, record):
        """Append one line to a .jsonl file of the run."""
        with open(self.path / f"{name}.jsonl", "a") as file:
            file.write(json.dumps(plain(record), separators=(",", ":")) + "\n")

    def frame(self, iteration, seconds, solution, truth):
        """Save a snapshot of the solution on the plot grid, and of its error.

        The fields are stored in single precision. The error is therefore
        taken here, in double precision: the difference of two stored fields
        would be rounding below about 1e-7. The truth is saved again only
        when it has changed.
        """
        files = dict(solution=f"frames/{iteration:06d}.f32", truth=None, error=None)
        np.asarray(solution, "<f4").tofile(self.path / files["solution"])
        if truth is not None:
            if not np.array_equal(truth, self.truth):
                self.truth, self.truth_file = truth, f"frames/{iteration:06d}-truth.f32"
                np.asarray(truth, "<f4").tofile(self.path / self.truth_file)
            files.update(truth=self.truth_file,
                         error=f"frames/{iteration:06d}-error.f32")
            np.abs(solution - truth).astype("<f4").tofile(self.path / files["error"])
        self.append("frames", dict(iteration=iteration, seconds=seconds,
                                   shape=solution.shape, **files))

    def subdomain(self, t0, t1, network, **summary):
        """Save the network of a finished time subdomain, and its summary."""
        eqx.tree_serialise_leaves(
            self.path / f"subdomain-{len(self.subdomains):03d}.eqx", network)
        self.subdomains.append((t0, t1, network))
        self.info["subdomains"].append(dict(t0=t0, t1=t1, **summary))
        self.save()

    def __call__(self, x):
        """Evaluate the solution at the points x, of shape (n, dim)."""
        if not self.subdomains:
            raise ValueError("the networks of this run are not loaded: give load its config")
        return predict(self.subdomains, np.atleast_2d(np.asarray(x, float)))

    @property
    def history(self):
        """Return the iterations of the run, as a list of dictionaries."""
        lines = (self.path / "iterations.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def series(self, key):
        """Return one quantity over the iterations, as an array."""
        return np.array([record[key] for record in self.history], float)


def load(path, config=None):
    """Open a finished run.

    The history needs nothing else. With the config of the run, the networks
    of its time subdomains are restored too, and the run can be evaluated.
    """
    run = Run(path)
    run.info = json.loads((run.path / "run.json").read_text())
    if config is not None:
        for i, subdomain in enumerate(run.info["subdomains"]):
            t0, t1 = subdomain["t0"], subdomain["t1"]
            like = config.network(jax.random.PRNGKey(0))
            file = run.path / f"subdomain-{i:03d}.eqx"
            network = eqx.tree_deserialise_leaves(file, like)
            run.subdomains.append((t0, t1, network))
    return run
