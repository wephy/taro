"""Implement the settings of a run.

Every setting of DSGNAR has a default, and the defaults are those of the
paper. A run normally sets the network, and the length of the time
subdomains for a time-dependent problem: consecutive intervals of time,
trained in turn, each by a network that starts from the end of the one
before.
"""

from dataclasses import asdict, dataclass
from typing import Callable

# The values of the settings that name a choice
CHOICES = {"factorisation": ("golub_kahan", "svd"),
           "weight_balance": ("bound", "gradient", "jacobian", "loss")}


@dataclass
class Config:
    """The settings of a run, grouped by role."""

    # A function from a random key to a network
    network: Callable

    # -- Sketched model -------------------------------------------------------
    # Columns of the parameter sketch S_p. None: about half the parameters.
    parameter_sketch: int | None = None
    # Rows of the residual sketch S_r. None: twice parameter_sketch.
    residual_sketch: int | None = None
    # Hashes of the CountSketch. 0: no residual sketch, every row is kept.
    n_hashes: int = 4
    # Draw the points of every condition afresh every this many iterations.
    # None: once for each time subdomain.
    refresh_every: int | None = None

    # -- Target ratio and step search -----------------------------------------
    # Stage-1 target of the first iteration, and of every stage-1 iteration
    # when target_rho_curvature is off
    target_rho: float = 0.1
    # Set the stage-1 target from the measured curvature of the residual
    target_rho_curvature: bool = True
    # Stage-2 target: short steps on an accurate model
    stage_2_rho: float = 0.9
    # Trial steps measured per level of the search, and the number of levels.
    # After the first level they are all new: inside the bracket of the level
    # before, or across the span next to it
    n_probes: int = 8
    telescope_levels: int = 3
    # The first level spans [radius / window_scale, radius * window_scale]
    window_scale: float = 20.0
    # Centre of the first search of a run
    initial_radius: float = 1.0
    # Bounds on the length of a step. A run ends once it takes a step of
    # length min_radius, or no longer step lowers the loss. max_radius None:
    # the general limit, or the limit of the network if it names one.
    min_radius: float = 1e-8
    max_radius: float | None = None
    # Newton iterations on the secular equation
    newton_iters: int = 40

    # -- Step correction ------------------------------------------------------
    geodesic: bool = True
    # Displacement of the central difference, as a fraction of the step
    geodesic_h: float = 0.1
    # Smallest displacement: on short steps the fraction is raised to keep it
    geodesic_min_displacement: float = 1e-2
    # Safeguard 1: the correction is at most cap / 4 of the step
    geodesic_cap: float = 4.0
    # Safeguard 2: the fraction of the plain prediction a correction may give up
    geodesic_pred_floor: float = 0.5

    # -- Truncated factorisation ----------------------------------------------
    # "golub_kahan", with the dense decomposition as a fallback, or "svd"
    factorisation: str = "golub_kahan"
    # Block size: the truncation size q grows one block at a time
    gk_block: int = 100
    # Fix q, rounded up to whole blocks, for fast approximate runs and for
    # high dimension
    fixed_q: int | None = None
    # Backward-error tolerance of the truncation
    gk_tol: float = 1e-17
    # The truncation is tested at the last lambda divided by this margin. A
    # search that measures a step below that lambda is made again on a longer
    # factorisation: a larger margin makes this rarer, and every q larger
    gk_lambda_margin: float = 1e4
    # Dense decomposition when the truncated step is this far from solving
    # the normal equations, relative to the gradient
    gk_fidelity_tol: float = 0.05
    # Dense decomposition while q is above this fraction of the sketch
    gk_dense_fraction: float = 0.8
    # Reuse a compiled size up to this factor above the q that is needed
    gk_reuse_factor: float = 1.1

    # -- Stages and exits -----------------------------------------------------
    # Stage 2 can start once lambda has fallen this many decades below its
    # peak in the time subdomain, or the loss this many. Fewer decades let it
    # start sooner, and more hold stage 1 longer.
    lambda_fall: float = 8.0
    loss_fall: float = 5.0
    # Iterations over which lambda must trend upwards for stage 2 to start
    lambda_history: int = 30
    # A run ends when the median loss of the last stall_window stage-2
    # iterations is within stall_decrease of the median of those before
    stall_window: int = 100
    stall_decrease: float = 0.1
    # Iterations per time subdomain. A safety net: runs end on the exits above.
    max_steps: int = 10_000

    # -- Condition weights ----------------------------------------------------
    # The quantity balanced across conditions: "bound", "gradient", "jacobian"
    # or "loss" (see weights.py)
    weight_balance: str = "bound"
    # Conditions that keep a weight of their own, {name: weight}. Every other
    # condition starts at one and is balanced
    fixed_weights: dict | None = None
    # Rate of the weight update, once per iteration
    alpha: float = 0.05
    # Start on the equilibrium of the initial network, found in the first
    # warm-up iteration, and make the first update of each subdomain with rate
    # 1
    weights_start_balanced: bool = True

    # -- Execution ------------------------------------------------------------
    # Points per batch: "auto" for the largest size that divides the points
    # and fits in memory, a number that divides them, or one for each
    # condition by name
    batch_size: int | str | dict = "auto"
    # Untimed iterations that compile every path before a run
    warmup_steps: int = 2
    # Where compiled programs are kept, so that a second run of the same
    # sizes does not compile them again. None keeps nothing.
    cache: str | None = "~/.cache/taro"
    seed: int = 0

    # -- Time subdomains -----------------------------------------------------
    # Length of a time subdomain. None: the whole time interval is one.
    dt: float | None = None
    # The times at which subdomains of unequal length meet, from the start of
    # the time interval. It replaces dt, and the run ends at the last of them.
    subdomain_boundaries: tuple | None = None
    # The next subdomain starts from theta + subdomain_perturb * theta_fresh
    subdomain_perturb: float = 0.05

    # -- Records --------------------------------------------------------------
    # Measure the error at the first iteration of a subdomain, and every this
    # many
    error_every: int = 5
    # Save a snapshot of the solution every this many iterations
    snapshot_every: int = 25

    def __post_init__(self):
        """Refuse a choice that does not exist, and a search or subdomains that cannot be."""
        for name, choices in CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} is one of {choices}, not {getattr(self, name)!r}")
        if self.n_probes < 2 or self.telescope_levels < 1:
            raise ValueError("a search needs at least two trial steps, and one level")
        if self.dt is not None and self.dt <= 0:
            raise ValueError(f"dt is the length of a time subdomain, not {self.dt!r}")

    def settings(self):
        """Return the settings as a dictionary, without the network."""
        settings = asdict(self)
        del settings["network"]
        return settings


def defaults():
    """Return the default value of every setting."""
    return Config(network=None).settings()


def two_figures(x):
    """Round x to two significant figures."""
    scale = 10 ** max(len(str(int(x))) - 2, 0)
    return max(1, int(round(x / scale) * scale))


def sketch_sizes(config, n_params, n_rows):
    """Return the parameter and residual sketch sizes of a run.

    By default the parameter sketch keeps about half the parameters, to two
    significant figures, and the residual sketch has twice as many rows.
    Without a residual sketch the rows are the n_rows residuals
    themselves. There are never fewer rows than columns: the sketched
    Jacobian could not resolve the columns it keeps.
    """
    d_p = config.parameter_sketch or min(n_params, two_figures(n_params / 2))
    d_r = config.residual_sketch or 2 * d_p
    d_r = d_r if config.n_hashes else n_rows
    if not d_p <= min(n_params, d_r):
        raise ValueError(
            f"need parameter_sketch ({d_p}) <= residual_sketch ({d_r}) and "
            f"<= the number of parameters ({n_params})")
    return d_p, d_r
