"""Implement the balancing of the conditions.

Conditions differ by orders of magnitude in the size of their residuals and
of their Jacobians. After every iteration the weights are updated to balance
a chosen quantity eta_m across the conditions: every w_m eta_m moves towards
their mean, so that at equilibrium w_m is proportional to 1 / eta_m.

Writing L_m for the mean squared residual of condition m and E_m for the mean
squared norm of its unweighted Jacobian rows, the gradient that the condition
contributes to the objective is bounded by w_m sqrt(L_m) sqrt(E_m). The
choices of eta_m = L_m^a E_m^b are listed with what each equalises.
"""

import numpy as np

# The exponents (a, b) of eta = L^a E^b
BALANCES = {
    "bound": (0.5, 0.5),     # equal gradient bounds: the default
    "gradient": (0.5, 0.0),  # equal weighted root-mean-square residuals
    "jacobian": (0.0, 1.0),  # equal weighted Jacobian rows
    "loss": (1.0, 0.0),      # equal weighted losses
}

# Added to w eta: the weight of a condition stops growing as its eta goes to zero
ETA_FLOOR = 1e-8


def flatten(arrays):
    """Join the per-condition arrays into one vector of scalar conditions."""
    return np.concatenate([np.asarray(a, float).ravel() for a in arrays])


def balance(weights, losses, energies, shares, fixed, alpha, quantity):
    """Return the weights after one update at rate alpha.

    weights, losses and energies hold one array per condition, of shape
    (groups, d). shares is how much each scalar condition counts in the
    means, and fixed marks those that keep their weight. A condition whose
    loss is exactly zero has nothing to balance, and is left alone.
    """
    a, b = BALANCES[quantity]
    w, L, E = flatten(weights), flatten(losses), flatten(energies)
    eta = L ** a * E ** b
    live = np.asarray(shares) * (L != 0.0) * ~np.asarray(fixed)
    if not live.any():
        return weights

    # Move every w eta towards their mean, then restore a mean weight of one
    mean = np.sum(live * w * eta) / np.sum(live)
    moved = w * (mean / (w * eta + ETA_FLOOR)) ** alpha
    moved = moved / (np.sum(live * moved) / np.sum(live))
    w = np.where(live > 0, moved, w)

    # Split the vector back into one array per condition
    sizes = np.cumsum([np.size(x) for x in weights])[:-1]
    return tuple(part.reshape(np.shape(x))
                 for part, x in zip(np.split(w, sizes), weights))
