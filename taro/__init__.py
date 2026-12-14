"""Train physics-informed neural networks with the DSGNAR optimiser.

A problem is a set of conditions on a function u, each a residual with the
points at which it is imposed. A network represents u, and DSGNAR trains it
to satisfy the conditions.
"""

import jax

# Every result of the paper is in double precision, and so is this package
jax.config.update("jax_enable_x64", True)

from . import sampling
from .config import Config
from .dsgnar import DSGNAR
from .networks import SeparableNetwork, SineNetwork, n_parameters
from .operators import diff, grad, grad2, grad_n, jet, laplacian
from .problem import Condition, Initial, Problem
from .run import load
from .train import condition_names, train
