"""Implement the search for the target step.

The regularised steps y(lambda) of the sketched model form a one-parameter
family. For each one the ratio

    rho = (L(theta) - L(theta + S_p y)) / pred(y)

compares the measured decrease of the objective with the decrease the model
predicts. DSGNAR does not choose lambda to make L small. It chooses the step
whose ratio meets a target, at the edge of the region in which the model can
be trusted.

The search places trial steps on a geometric grid of step lengths, measures
their ratios, and telescopes into the interval where the target is crossed.
Every trial step is corrected for the curvature of the residual, which the
Gauss-Newton model neglects (geodesic acceleration; Transtrum, Machta and
Sethna, 2011).
"""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from . import sketch as sk
from .factorise import safe_inverse, solve_lambda
from .model import measure

# Points of the fine grid on which the interpolant is searched for its crossing
FINE_GRID = 512

# Singular values recorded per iteration, evenly spaced in rank
SPECTRUM_SAMPLES = 17

# Trial steps whose ratios miss the target by amounts within this fraction of
# the target of each other count as equally close to it
TIE = 0.1


def pchip(x, y, x_fine):
    """Evaluate the monotone cubic interpolant of (x, y) at x_fine.

    This is the piecewise cubic Hermite interpolant of Fritsch and Carlson.
    It never overshoots, so a non-increasing y gives a non-increasing curve.
    """
    tiny = jnp.finfo(x.dtype).tiny
    h = x[1:] - x[:-1]
    slope = (y[1:] - y[:-1]) / (h + tiny)

    def interior(s0, s1, h0, h1):
        """Slope at an interior point: a weighted harmonic mean."""
        w0, w1 = 2.0 * h1 + h0, h1 + 2.0 * h0
        harmonic = (w0 + w1) / (w0 / (s0 + tiny) + w1 / (s1 + tiny))
        return jnp.where(jnp.sign(s0) * jnp.sign(s1) > 0, harmonic, 0.0)

    def end(s0, s1, h0, h1):
        """Slope at an end point, kept to the sign of its interval."""
        d = ((2.0 * h0 + h1) * s0 - h0 * s1) / (h0 + h1)
        return jnp.where(jnp.sign(d) == jnp.sign(s0), d, 0.0)

    d = jnp.concatenate([
        end(slope[0], slope[1], h[0], h[1])[None],
        jax.vmap(interior)(slope[:-1], slope[1:], h[:-1], h[1:]),
        end(slope[-1], slope[-2], h[-1], h[-2])[None]])

    i = jnp.clip(jnp.searchsorted(x, x_fine) - 1, 0, x.shape[0] - 2)
    width = x[i + 1] - x[i]
    t = (x_fine - x[i]) / (width + tiny)
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * y[i]
            + (t ** 3 - 2 * t ** 2 + t) * width * d[i]
            + (3 * t ** 2 - 2 * t ** 3) * y[i + 1]
            + (t ** 3 - t ** 2) * width * d[i + 1])


def envelope(rhos):
    """Make measured ratios non-increasing in the step length.

    Ratios are clipped to [-1, 1] and replaced by their running minimum from
    the shortest step. A ratio that is not finite counts as -1.
    """
    rhos = jnp.where(jnp.isfinite(rhos), rhos, -1.0)
    return jax.lax.cummin(jnp.clip(rhos, -1.0, 1.0))


def closest(radii, rhos, target):
    """Return the index of the trial step whose positive ratio is closest to target.

    Steps that are equally close, to within TIE, are told apart by length, and
    the longest is taken. Near convergence the ratio of short steps levels off
    below one, and can do so just below the target. No step then meets the
    target, and the ratios of steps many orders of magnitude apart differ in
    the second decimal place: the shortest must not win on that.
    """
    positive = jnp.isfinite(rhos) & (rhos > 0.0)
    miss = jnp.where(positive, jnp.abs(rhos - target), jnp.inf)
    tied = positive & (miss <= jnp.min(miss) + TIE * target)
    return jnp.argmax(jnp.where(tied, radii, -jnp.inf))


def search(params, static, radius, lam, model, factorisation, residuals, rows,
           weights, groups, target, *, n_hashes, batch_sizes, trial_sizes,
           n_probes, telescope_levels, window_scale, min_radius, max_radius,
           newton_iters, geodesic, geodesic_h, geodesic_min_displacement,
           geodesic_cap, geodesic_pred_floor):
    """Find the step whose ratio meets the target, and take it.

    radius is the length of the last accepted step, on which the search is
    centred, and lam its regularisation. Returns the new parameters and a
    record of the iteration.
    """
    theta, unflatten = ravel_pytree(params)
    finfo = jnp.finfo(theta.dtype)
    sigma, U, Vt = factorisation
    lift = jax.vmap(lambda y: sk.lift(y, model.sketch))
    conditions = (theta, unflatten, static, residuals, rows, weights, groups,
                  trial_sizes)

    # Components of the gradient along the right singular vectors
    g = sigma * (U.T @ model.r)

    def to_lambda(radii):
        """Return the lambda of each step length."""
        return solve_lambda(sigma, g, radii, newton_iters)

    def predicted(c):
        """Predicted decrease of the step with coefficients c in the basis V."""
        return -(c @ g) - 0.5 * jnp.sum((c * sigma) ** 2, axis=1)

    def ratio(decrease, pred):
        """Ratio of a step. A step the model expects to go uphill is excluded."""
        return jnp.where(pred > 0.0, decrease / (pred + finfo.tiny), -jnp.inf)

    # -- The reference curvature ---------------------------------------------
    # The second directional derivative of the residual, a, is measured once
    # per iteration by a central difference along the plain step of length
    # radius. It is quadratic in the step, so every trial step rescales it.
    radius = jnp.clip(radius, min_radius, max_radius)
    if geodesic:
        lam_ref = to_lambda(radius[None])
        y_ref = (-g * safe_inverse(sigma ** 2 + lam_ref[:, None])) @ Vt
        norm_ref = jnp.linalg.norm(y_ref)
        h = jnp.maximum(geodesic_h, jnp.minimum(
            1.0, geodesic_min_displacement / (norm_ref + finfo.tiny)))
        _, _, r_displaced = measure(
            lift(jnp.concatenate([h * y_ref, -h * y_ref])), *conditions,
            replay=(model, n_hashes, batch_sizes))
        a_ref = ((r_displaced[0] + r_displaced[1] - 2.0 * model.r) / h ** 2) @ U

    def family(radii):
        """Return the trial steps of these lengths.

        Each is the plain step y1 plus half of the correction y2, the same
        filter applied to the curvature a. Two safeguards scale y2 down.
        Returns the steps in parameter space, their predicted decreases,
        their lambdas, and the curvature chi = |y2 / 2| / |y1| of each.
        """
        lams = to_lambda(radii)
        inverse = safe_inverse(sigma[None, :] ** 2 + lams[:, None])
        c1 = -g[None, :] * inverse
        y1 = c1 @ Vt
        if not geodesic:
            return lift(y1), predicted(c1), lams, jnp.zeros_like(lams)

        norms = jnp.linalg.norm(y1, axis=1)
        a = ((norms / (norm_ref + finfo.tiny)) ** 2)[:, None] * a_ref[None, :]
        c2 = -(a * sigma) * inverse
        y2 = c2 @ Vt
        chi = 0.5 * jnp.linalg.norm(y2, axis=1) / (norms + finfo.tiny)

        # Safeguard 1: the correction stays bounded relative to the step
        s = jnp.minimum(1.0, geodesic_cap / (4.0 * chi + finfo.tiny))[:, None]
        c2, y2 = c2 * s, y2 * s

        # Safeguard 2: the prediction keeps a fraction 1 - kappa of the plain
        # one. pred(y1 + s y2 / 2) is a quadratic in s, and s is its largest
        # admissible value in [0, 1].
        plain = predicted(c1)
        linear = lams * jnp.sum(c1 * 0.5 * c2, axis=1)
        quadratic = 0.5 * jnp.sum((0.5 * c2 * sigma) ** 2, axis=1)
        s = (linear + jnp.sqrt(jnp.maximum(
            linear ** 2 + 4.0 * quadratic * geodesic_pred_floor * plain, 0.0))
            ) / (2.0 * quadratic + finfo.tiny)
        s = jnp.clip(s, 0.0, 1.0)[:, None]
        c2, y2 = c2 * s, y2 * s
        return lift(y1 + 0.5 * y2), predicted(c1 + 0.5 * c2), lams, chi

    def sweep(radii):
        """Measure the ratios of trial steps of the given lengths."""
        steps, pred, _, _ = family(radii)
        loss, _, _ = measure(steps, *conditions)
        return ratio(model.loss - loss, pred), loss

    def plan(radii, rhos):
        """Return where the next level measures, from the points of this one.

        Its n_probes trial lengths are all new. Where two neighbouring points
        bracket the target they divide that interval, whose ends are already
        measured. Otherwise they cross the next span: above the points when
        every one meets the target, below them when none does.

        Returns whether there is anywhere to go, the trial lengths in
        ascending order, the lengths and the ratios of the two points of this
        level that complete the grid of the next (the ends of the bracket, or
        the two points nearest the span), and whether the target is bracketed
        and whether the search moves up.
        """
        n = radii.shape[0]
        above = envelope(rhos) >= target
        crossing = above[:-1] & ~above[1:]
        i = jnp.maximum(jnp.max(jnp.where(crossing, jnp.arange(n - 1), -1)), 0)
        bracketed, up = jnp.any(crossing), jnp.all(above)
        steps = jnp.arange(1, n_probes + 1)

        # Across the bracket, both ends left out
        within = radii[i] * (radii[i + 1] / radii[i]) ** (steps / (n_probes + 1))

        # Across the next span, from the end it shares with this level
        near = jnp.where(up, radii[-1], radii[0])
        far = jnp.where(up, jnp.minimum(near * radii[-1] / radii[0], max_radius),
                        jnp.maximum(near * radii[0] / radii[-1], min_radius))
        beyond = (near * (far / near) ** (steps / n_probes)).at[-1].set(far)

        kept = jnp.where(bracketed, jnp.stack([i, i + 1]), jnp.where(
            up, jnp.array([n - 2, n - 1]), jnp.array([0, 1])))
        return (bracketed | (far != near), jnp.where(bracketed, within, jnp.sort(beyond)),
                radii[kept], rhos[kept], bracketed, up)

    def join(kept, new, bracketed, up):
        """Return the points of a level in ascending order: two kept, the rest new."""
        return jnp.where(bracketed, jnp.concatenate([kept[:1], new, kept[1:]]), jnp.where(
            up, jnp.concatenate([kept, new]), jnp.concatenate([new, kept])))

    def cross(radii, rhos):
        """Return whether the interpolant of the points meets the target, and where.

        The points are interpolated against log(length). Without a crossing,
        the end of the points nearer to the target is returned.
        """
        log_fine = jnp.linspace(jnp.log(radii[0]), jnp.log(radii[-1]), FINE_GRID)
        above = pchip(jnp.log(radii), envelope(rhos), log_fine) >= target
        crossing = above[:-1] & ~above[1:]
        i = jnp.maximum(jnp.max(jnp.where(crossing, jnp.arange(FINE_GRID - 1), -1)), 0)
        edge = jnp.where(jnp.all(above), log_fine[-1], log_fine[0])
        return jnp.any(crossing), jnp.exp(jnp.where(
            jnp.any(crossing), 0.5 * (log_fine[i] + log_fine[i + 1]), edge))

    # -- The telescoping search ----------------------------------------------
    # The first level covers a wide window around radius. Each later level
    # measures n_probes new trial steps, and takes two points of the level
    # before with them.
    lo = jnp.maximum(radius / window_scale, min_radius)
    top = jnp.minimum(radius * window_scale, max_radius)
    # The ends of a grid are exact, so that a search at a limit is seen to be there
    first_radii = jnp.geomspace(lo, top, n_probes).at[0].set(lo).at[-1].set(top)
    first_rhos, first_losses = sweep(first_radii)

    def more(carry):
        """Report whether another level can refine or move the search."""
        return carry[0][0] & (carry[-1] < telescope_levels)

    def descend(carry):
        """Measure the trial steps of the next level, and plan the one after."""
        (_, new, kept_radii, kept_rhos, bracketed, up), _, _, all_radii, all_rhos, all_losses, level = carry
        new_rhos, new_losses = sweep(new)
        radii = join(kept_radii, new, bracketed, up)
        rhos = join(kept_rhos, new_rhos, bracketed, up)
        return (plan(radii, rhos), radii, rhos, all_radii.at[level].set(new),
                all_rhos.at[level].set(new_rhos), all_losses.at[level].set(new_losses), level + 1)

    # Until a later level is measured, its points stand for those of the first
    every_level = lambda x: jnp.tile(x, (telescope_levels, 1))
    stand_in = lambda x: jnp.concatenate([x[:1], x, x[-1:]])
    _, radii, rhos, all_radii, all_rhos, all_losses, levels = jax.lax.while_loop(
        more, descend,
        (plan(first_radii, first_rhos), stand_in(first_radii), stand_in(first_rhos),
         every_level(first_radii), every_level(first_rhos), every_level(first_losses),
         jnp.ones((), jnp.int32)))

    # -- The crossing ---------------------------------------------------------
    # The points of the final level are interpolated, and the crossing is
    # where the interpolant meets the target.
    bracketed, crossing_radius = (
        jnp.where(levels == 1, one, later) for one, later in zip(
            cross(first_radii, first_rhos), cross(radii, rhos)))

    # -- The choice -----------------------------------------------------------
    # The step at the crossing is measured and taken if its ratio is positive.
    # Without a bracket, or if that ratio is not positive, the step is the
    # trial step whose envelope ratio is positive and closest to the target,
    # the longest of those equally close. If there is none, the iteration is
    # rejected.
    # The choice is made on the envelope of the ratios over all trial steps of
    # the search, in order of length: when every trial step meets the target,
    # the longest is taken
    trial_radii, trial_rhos = all_radii.reshape(-1), all_rhos.reshape(-1)
    order = jnp.argsort(trial_radii)
    trial = closest(trial_radii, jnp.zeros_like(trial_rhos).at[order].set(
        envelope(trial_rhos[order])), target)
    candidates = jnp.stack([crossing_radius, trial_radii[trial]])
    steps, pred, lams, chi = family(candidates)
    loss, losses, _ = measure(steps, *conditions)
    rho = ratio(model.loss - loss, pred)

    positive = jnp.isfinite(rho) & (rho > 0.0)
    usable = positive & jnp.stack([bracketed, jnp.asarray(True)])
    chosen = jnp.argmax(usable)
    accepted = usable[chosen]

    # A rejected iteration moves the next search one window down
    theta = theta + jnp.where(accepted, steps[chosen], 0.0)
    next_radius = jnp.where(accepted, candidates[chosen], jnp.maximum(
        crossing_radius / window_scale, min_radius))

    resolved = sigma > finfo.eps * jnp.max(sigma)
    last = jnp.maximum(jnp.sum(sigma > 0) - 1, 0)
    ranks = jnp.round(jnp.linspace(0, last, SPECTRUM_SAMPLES)).astype(jnp.int32)
    record = dict(
        loss_before=model.loss,
        loss=jnp.where(accepted, loss[chosen], model.loss),
        losses=[jnp.where(accepted, after[chosen], before)
                for after, before in zip(losses, model.losses)],
        rho=jnp.where(jnp.isfinite(rho[chosen]), rho[chosen], -1.0),
        lam=jnp.where(accepted, lams[chosen], lam),
        radius=next_radius,
        length=candidates[chosen],
        pred=pred[chosen],
        chi=chi[chosen],
        accepted=accepted,
        bracketed=bracketed,
        from_crossing=chosen == 0,
        crossing=crossing_radius,
        levels=levels,
        trial_radii=all_radii,
        trial_rhos=all_rhos,
        trial_lams=to_lambda(all_radii.reshape(-1)).reshape(all_radii.shape),
        trial_losses=all_losses,
        # The two steps measured at the end: the crossing, and the closest trial
        candidate_radii=candidates,
        candidate_rhos=rho,
        candidate_lams=lams,
        candidate_preds=pred,
        candidate_chis=chi,
        # The smallest lambda any step of this search used
        lam_lowest=to_lambda(jnp.maximum(jnp.max(all_radii), jnp.max(candidates))[None])[0],
        # The length of the step without regularisation: where it is shorter
        # than the step taken, the step length does not bind
        undamped=jnp.linalg.norm(jnp.where(resolved, g * safe_inverse(sigma ** 2), 0.0)),
        sigma_max=jnp.max(sigma),
        sigma_min=jnp.min(jnp.where(resolved, sigma, jnp.inf)),
        spectrum=sigma[ranks])
    return unflatten(theta), record
