"""Implement the two stages of a run, and its exits.

In the first stage a low target ratio takes long steps. The regularisation
lambda falls by many orders of magnitude while the objective falls slowly.
Once lambda has stopped falling, the second stage takes a high target, and
short steps on an accurate model bring the objective down quickly.

A run ends when its search runs out of step lengths, when the loss of the
second stage stops falling, or at the iteration budget.

Everything here reads the history of the run so far, on the host.
"""

import numpy as np

# The first-stage target is a power law in the curvature chi, clamped, with
# chi the median of its last few values.
TARGET_AT_ONE = 0.15
TARGET_POWER = np.log2(3.0)
TARGET_RANGE = (0.02, 0.3)
CURVATURE_WINDOW = 10

# Iterations at the start of a run left out of the rebound test, and the
# running median of lambda on which a rebound must show too
BURN_IN = 5
REBOUND_MEDIAN = 10


def target_from_curvature(chis):
    """Return the first-stage target for the measured curvatures chis.

    A low curvature means the residual is close to linear along the step, so
    the model stays faithful over long steps and a low target can be used. A
    high curvature calls for a higher target.
    """
    chi = np.median(chis[-CURVATURE_WINDOW:])
    return float(np.clip(TARGET_AT_ONE * chi ** TARGET_POWER, *TARGET_RANGE))


def log10(values):
    """Return log10 of a positive series, safe at zero."""
    return np.log10(np.maximum(np.asarray(values, float), np.finfo(float).tiny))


def running_median(values, window):
    """Return the trailing running median of a series."""
    return np.array([np.median(values[max(0, i - window + 1):i + 1])
                     for i in range(len(values))])


def fell(values, decades, smooth=9):
    """Report whether a positive series has fallen decades below its peak."""
    smoothed = running_median(log10(values), smooth)
    peak = int(np.argmax(smoothed))
    return smoothed[peak] - smoothed[peak:].min() >= decades


def rising(values, window):
    """Report whether the last window of a positive series trends upwards."""
    if len(values) < window:
        return False
    x, y = np.arange(window), log10(values[-window:])
    correlation = np.corrcoef(x, y)[0, 1]
    return np.polyfit(x, y, 1)[0] > 1e-4 and correlation > 0.1


def rebounded(lams, history):
    """Report whether lambda has reached its minimum and started to rise.

    It must rise over the last history iterations, and on its running median
    too, so that one spike cannot pass.
    """
    median = 10.0 ** running_median(log10(lams), REBOUND_MEDIAN)
    return rising(lams[BURN_IN:], history) and rising(median[BURN_IN:], history)


def stage_one_over(lams, losses, history, lambda_fall, loss_fall):
    """Report whether the first stage is over: lambda has rebounded.

    history is the number of iterations the test reads, and needs. Before a
    rebound can count, lambda must have fallen lambda_fall decades below its
    peak, or the loss loss_fall decades. The loss speaks for a subdomain on
    which lambda falls by less.
    """
    if len(lams) < history:
        return False
    if not (fell(lams, lambda_fall) or fell(losses, loss_fall)):
        return False
    return rebounded(lams, history)


def stalled(losses, window, decrease):
    """Report whether the loss has stopped improving.

    losses are those from the start of the second stage. It has stopped
    unless the median of the last window is below the median of the window
    before by the fraction decrease.
    """
    if len(losses) < 2 * window:
        return False
    before = np.median(losses[-2 * window:-window])
    return not np.median(losses[-window:]) < (1.0 - decrease) * before


class Stages:
    """The stage of one run of the optimiser, and when the run ends."""

    def __init__(self, config):
        """Start in stage 1, with no history."""
        self.config = config
        self.stage, self.switched_at, self.exit = 1, None, None
        self.lams, self.losses, self.chis = [], [], []

    def target(self):
        """Return the target ratio of the next iteration."""
        if self.stage == 2:
            return self.config.stage_2_rho
        if self.config.target_rho_curvature and self.config.geodesic and self.chis:
            return target_from_curvature(self.chis)
        return self.config.target_rho

    def update(self, state, record):
        """Take in one iteration: move to stage 2, or end the run."""
        config = self.config
        self.lams.append(float(state.lam))
        self.losses.append(float(record["loss"]))
        self.chis.append(float(record["chi"]))
        step = len(self.lams)

        over = self.stage == 1 and stage_one_over(
            self.lams, self.losses, config.lambda_history, config.lambda_fall,
            config.loss_fall)
        # The search has run out of lengths when it tried its shortest one and
        # either took it, or found no step of any length that lowers the loss.
        # The lengths are spaced by a logarithm, which rounds.
        shortest = config.min_radius * (1.0 + 1e-9)
        if over:
            self.stage, self.switched_at = 2, step
        elif record["accepted"] and float(record["length"]) <= shortest:
            self.exit = "step length at its minimum"
        elif not record["accepted"] and float(record["trial_radii"].min()) <= shortest:
            self.exit = "no step lowers the loss"
        elif self.stage == 2 and stalled(self.losses[self.switched_at - 1:],
                                         config.stall_window, config.stall_decrease):
            self.exit = "loss stalled"
        elif step >= config.max_steps:
            self.exit = "iteration budget"
