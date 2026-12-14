"""Test the pieces of the optimiser against what they are meant to compute."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import taro  # noqa: F401  (enables double precision)
from taro import batching
from taro import factorise as fc
from taro import sketch as sk
from taro.search import closest
from taro.weights import BALANCES, balance, flatten


def test_parameter_sketch_is_an_adjoint_pair_with_orthonormal_columns():
    """J S_p and S_p y use the same S_p, and S_p keeps the length of a step."""
    n, d = 343, 120                      # 343 = 7^3: no padding, so exactly orthonormal
    sketch = sk.srct(jax.random.PRNGKey(0), n, d, jnp.float64)
    J = jax.random.normal(jax.random.PRNGKey(1), (5, n))
    y = jax.random.normal(jax.random.PRNGKey(2), (d,))
    assert np.allclose(sk.sketch_parameters(J, sketch) @ y, J @ sk.lift(y, sketch))
    assert np.isclose(jnp.linalg.norm(sk.lift(y, sketch)), jnp.linalg.norm(y))


def test_residual_sketch_is_replayed_from_its_key():
    """A residual sketched later lands where the build put it."""
    key, rows, d_r = jax.random.PRNGKey(3), 64, 40
    r = jax.random.normal(jax.random.PRNGKey(4), (3 * rows,))
    built, step_key = jnp.zeros(d_r), key
    for batch in r.reshape(3, rows):
        step_key, batch_key = jax.random.split(step_key)
        built += sk.count_sketch(batch_key, d_r, 4, batch)[0]
    assert np.allclose(sk.sketch_residual(key, d_r, 4, r, rows), built)


def test_lambda_gives_the_step_its_length():
    """solve_lambda inverts the length of the regularised step."""
    sigma = jnp.logspace(0, -8, 50)
    g = sigma * jax.random.normal(jax.random.PRNGKey(5), (50,))
    radii = jnp.array([1e-3, 1e-1, 1.0, 30.0])
    lams = fc.solve_lambda(sigma, g, radii, 40)
    lengths = jnp.linalg.norm(g / (sigma ** 2 + lams[:, None]), axis=1)
    assert np.allclose(lengths, radii, rtol=1e-10)


def test_truncated_factorisation_gives_the_dense_step():
    """Golub-Kahan stops early and still reproduces the step of the full SVD."""
    key = jax.random.PRNGKey(6)
    U, _ = jnp.linalg.qr(jax.random.normal(key, (300, 200)))
    V, _ = jnp.linalg.qr(jax.random.normal(jax.random.fold_in(key, 1), (200, 200)))
    J = (U * jnp.logspace(0, -12, 200)) @ V.T
    r = jax.random.normal(jax.random.fold_in(key, 2), (300,))
    lam = 1e-6

    def step(f):
        return -(f.sigma * (f.U.T @ r) / (f.sigma ** 2 + lam)) @ f.Vt

    truncated, info = fc.golub_kahan(J, r, lam, key, block=20, tol=1e-17)
    assert info["passed"] and info["q_needed"] < 200
    assert np.allclose(step(truncated), step(fc.svd(J)), rtol=1e-8, atol=1e-10)


def test_the_longest_of_equally_close_steps_is_taken():
    """A ratio level just below the target does not send the search to its shortest step."""
    radii = jnp.array([1e-8, 1e-6, 1e-4, 3e-3, 7e-3, 2e-2])
    level = jnp.array([0.90, 0.89, 0.89, 0.88, 1.02, -3.4])
    assert radii[closest(radii, level, 0.9)] == 3e-3

    # A ratio that rises to the target only as the step shrinks does
    collapsed = jnp.array([0.85, 0.60, 0.30, 0.10, 0.02, -3.4])
    assert radii[closest(radii, collapsed, 0.9)] == 1e-8


@pytest.mark.parametrize("quantity", BALANCES)
def test_a_balance_equalises_its_quantity(quantity):
    """At rate one every w eta is the same. At rate a half, they are half as far apart."""
    rng = np.random.default_rng(0)
    weights, losses, energies = (
        [rng.uniform(1.0, 10.0, (1, d)) for d in (1, 2, 1)] for _ in range(3))
    a, b = BALANCES[quantity]
    eta = flatten(losses) ** a * flatten(energies) ** b
    spread = lambda w: np.ptp(np.log(flatten(w) * eta))
    update = lambda alpha: balance(weights, losses, energies, np.ones(4),
                                   np.zeros(4, bool), alpha, quantity)
    assert spread(update(1.0)) < 1e-6
    assert np.isclose(spread(update(0.5)), 0.5 * spread(weights), rtol=1e-6)
    assert np.isclose(flatten(update(0.5)).mean(), 1.0)
    assert [w.shape for w in update(0.5)] == [w.shape for w in weights]


def test_a_fixed_or_satisfied_condition_keeps_its_weight():
    """The other conditions are balanced among themselves, to a mean weight of one."""
    weights = [np.array([[2.0]]), np.array([[1.0, 5.0]]), np.array([[1.0]])]
    losses = [np.array([[4.0]]), np.array([[0.0, 9.0]]), np.array([[1.0]])]
    energies = [np.ones((1, 1)), np.ones((1, 2)), np.ones((1, 1))]
    fixed = np.array([False, False, True, False])
    new = flatten(balance(weights, losses, energies, np.ones(4), fixed, 1.0, "loss"))
    assert new[1] == 1.0 and new[2] == 5.0
    assert np.isclose(4.0 * new[0], new[3]) and np.isclose(new[0] + new[3], 2.0)


class Trial:
    """A compiled trial of one batch size, in place of a real one: it fits up to a limit."""

    def __init__(self, size, limit, ran):
        """Initialise attributes."""
        self.size, self.limit, self.ran = size, limit, ran

    def lower(self):
        """Return the program before it is compiled."""
        return self

    def compile(self):
        """Return the compiled program."""
        return self

    def __call__(self):
        """Run the trial, or run out of memory."""
        self.ran.append(self.size)
        if self.size > self.limit:
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")


def test_the_largest_batch_divides_the_points_and_fits(monkeypatch):
    """Sizes are skipped on their footprint where it is known, and on failing where not."""
    ran = []
    trial = lambda limit: (lambda size: (Trial(size, limit, ran), (), {}))
    monkeypatch.setattr(batching.jax, "clear_caches", lambda: None)

    # A device that does not report its memory: a size it is safe to assume
    monkeypatch.setattr(batching, "free_memory", lambda: None)
    assert batching.largest_batch(6000, trial(6000)) == 3000 and not ran

    # A known footprint, here one byte a point: nothing larger than memory is run
    monkeypatch.setattr(batching, "free_memory", lambda: 300)
    monkeypatch.setattr(batching, "footprint", lambda compiled: compiled.size)
    assert batching.largest_batch(1000, trial(1000)) == 250 and max(ran) == 250

    # An unknown footprint: each size is run, down to one that does not fail
    monkeypatch.setattr(batching, "footprint", lambda compiled: None)
    assert batching.largest_batch(1000, trial(100)) == 100
    assert batching.out_of_memory(RuntimeError("Failed to initialize BLAS support"))
    assert not batching.out_of_memory(ValueError("shapes do not match"))
