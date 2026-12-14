"""Implement the factorisation of the sketched Jacobian.

Every step of an iteration follows from one thin singular value decomposition
J~ = U diag(sigma) V^T. The dense decomposition resolves every singular
direction. The truncated one, a block Golub-Kahan bidiagonalisation, resolves
only the q directions that the steps of the iteration use.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Factorisation(NamedTuple):
    """A thin singular value decomposition J~ = U diag(sigma) Vt."""
    sigma: jax.Array
    U: jax.Array
    Vt: jax.Array


@jax.jit
def svd(J):
    """Return the dense singular value decomposition of J."""
    U, sigma, Vt = jnp.linalg.svd(J, full_matrices=False)
    return Factorisation(sigma, U, Vt)


def safe_inverse(x):
    """Return 1 / x, and 0 where x is 0."""
    return jnp.where(x > 0, 1.0 / jnp.where(x > 0, x, 1.0), 0.0)


# ---------------------------------------------------------------------------
# Step length to regularisation
# ---------------------------------------------------------------------------

def solve_lambda(sigma, g, radii, newton_iters):
    """Return the lambda whose step has each of the lengths in radii.

    The step y(lambda) has components -g_i / (sigma_i^2 + lambda), with
    g_i = sigma_i u_i^T r~, and its length decreases in lambda. The root of
    |y(lambda)| = radius is found by Newton's method on the secular equation
    1 / |y(lambda)| = 1 / radius, which is nearly linear in lambda.

    lambda is kept above (eps sigma_max)^2. Below it sigma_i^2 + lambda rounds
    to sigma_i^2 for every resolved singular value, so no step changes. A
    radius longer than the step at this floor returns the floor.
    """
    finfo = jnp.finfo(sigma.dtype)
    floor = (finfo.eps * jnp.max(sigma)) ** 2

    def newton(_, lam):
        """Take one Newton step on 1 / |y(lambda)| = 1 / radius."""
        inverse = safe_inverse(sigma[None, :] ** 2 + lam[:, None])
        y2 = (g[None, :] * inverse) ** 2
        length = jnp.sqrt(jnp.sum(y2, axis=1))
        slope = jnp.sum(y2 * inverse, axis=1)
        lam = lam + length ** 2 / (slope + finfo.tiny) * (length - radii) / radii
        return jnp.maximum(lam, floor)

    return jax.lax.fori_loop(0, newton_iters, newton, jnp.full_like(radii, floor),
                             unroll=max(1, min(20, newton_iters)))


# ---------------------------------------------------------------------------
# Truncated factorisation: block Golub-Kahan bidiagonalisation
# ---------------------------------------------------------------------------
#
# With block size b, and after q = n b columns, the bidiagonalisation gives
# orthonormal bases U_{q+b} and V_q and a block lower bidiagonal B_q with
#
#     J~ V_q = U_{q+b} B_q.
#
# The first block of U holds r~ / |r~|, so the columns of V_q span a Krylov
# subspace that contains the gradient J~^T r~. One singular value
# decomposition of the small matrix B_q then gives q singular triples of J~.
#
# The size q grows one block at a time until the step at a reference lambda
# passes the backward-error test of LSQR (Paige and Saunders, 1982),
#
#     |J~^T (r~ + J~ y) + lambda y| <= tol |[B_q; sqrt(lambda) I]|_F |rbar|,
#
# which is updated block by block from a QR factorisation of the regularised
# bidiagonal problem. The tolerance is far below the usual LSQR values:
# stopping earlier leaves out weakly determined directions, and that
# truncation would regularise the step in a way lambda cannot remove.

@functools.lru_cache(maxsize=None)
def kernels(m, n, q_max, b, dtype_name):
    """Compile the pieces of the bidiagonalisation for one problem size."""
    dtype = jnp.dtype(dtype_name)
    n_blocks = q_max // b

    def orthonormalise(Q, X):
        """Return an orthonormal basis of X against Q, and its coefficients.

        Each new block is projected and normalised twice. Once the Krylov
        subspace has used up the numerical range of J~, a projected block is
        mostly cancellation, and a single pass leaves it far from orthogonal.
        """
        for _ in range(2):
            X = X - Q @ (Q.T @ X)
        Q1, R1 = jnp.linalg.qr(X)
        for _ in range(2):
            Q1 = Q1 - Q @ (Q.T @ Q1)
        Q2, R2 = jnp.linalg.qr(Q1)
        return Q2, R2 @ R1

    @jax.jit
    def start(J, r, key):
        """Start from r and b - 1 random vectors."""
        random = jax.random.normal(key, (m, b - 1), dtype)
        U1, R = jnp.linalg.qr(jnp.concatenate([r[:, None], random], axis=1))
        U = jnp.zeros((m, q_max + b), dtype).at[:, :b].set(U1)
        V = jnp.zeros((n, q_max), dtype)
        V1, A = orthonormalise(V, J.T @ U1)
        V = V.at[:, :b].set(V1)
        B = jnp.zeros((q_max + b, q_max), dtype).at[:b, :b].set(A.T)
        return U, V, B, R[:, 0]

    @jax.jit
    def advance(J, U, V, B, c):
        """Add block c + 1 of U and, while there is room, of V."""
        lo = (c - 1) * b
        Vc = jax.lax.dynamic_slice(V, (0, lo), (n, b))
        Uc = jax.lax.dynamic_slice(U, (0, lo), (m, b))
        Ac = jax.lax.dynamic_slice(B, (lo, lo), (b, b))

        def next_u(args):
            """Add the next block of U, and the block of B below the diagonal."""
            U, B = args
            U_new, B_new = orthonormalise(U, J @ Vc - Uc @ Ac)
            return (jax.lax.dynamic_update_slice(U, U_new, (0, c * b)),
                    jax.lax.dynamic_update_slice(B, B_new, (c * b, lo)))

        U, B = jax.lax.cond(c * b < m, next_u, lambda args: args, (U, B))
        U_new = jax.lax.dynamic_slice(U, (0, c * b), (m, b))
        B_new = jax.lax.dynamic_slice(B, (c * b, lo), (b, b))

        def next_v(args):
            """Add the next block of V, and the next diagonal block of B."""
            V, B = args
            V_new, A_new = orthonormalise(V, J.T @ U_new - Vc @ B_new.T)
            return (jax.lax.dynamic_update_slice(V, V_new, (0, c * b)),
                    jax.lax.dynamic_update_slice(B, A_new.T, (c * b, c * b)))

        V, B = jax.lax.cond(c < n_blocks, next_v, lambda args: args, (V, B))
        return U, V, B

    @jax.jit
    def test_start(B, rhs):
        """Start the QR factorisation behind the backward-error test."""
        return dict(carry=B[:b, :b], rhs=rhs, residual=jnp.zeros((), dtype),
                    frobenius=jnp.zeros((), dtype))

    @jax.jit
    def test_step(state, B, c, lam):
        """Fold block c into the QR and return the backward-error ratio."""
        lo = (c - 1) * b
        below = jax.lax.dynamic_slice(B, (c * b, lo), (b, b))
        ahead = jax.lax.dynamic_slice(B, (c * b, c * b), (b, b))
        diagonal = jax.lax.dynamic_slice(B, (lo, lo), (b, b))
        zeros = jnp.zeros((b, b), dtype)

        # Eliminate column block c of [B; sqrt(lambda) I]
        column = jnp.concatenate(
            [state["carry"], below, jnp.sqrt(lam) * jnp.eye(b, dtype=dtype)])
        Q, R = jnp.linalg.qr(column, mode="complete")
        fill = Q.T @ jnp.concatenate([zeros, ahead, zeros])
        rhs = Q.T @ jnp.concatenate([state["rhs"], jnp.zeros((2 * b,), dtype)])

        # Compress the rows left over: only column block c + 1 lives there
        Q2, carry = jnp.linalg.qr(fill[b:], mode="complete")
        rest = Q2.T @ rhs[b:]
        state = dict(
            carry=carry[:b], rhs=rest[:b],
            residual=state["residual"] + jnp.sum(rest[b:] ** 2),
            frobenius=state["frobenius"] + jnp.sum(diagonal ** 2) + jnp.sum(below ** 2))

        y = jax.scipy.linalg.solve_triangular(R[:b], rhs[:b], lower=False)
        error = jnp.linalg.norm(ahead.T @ (below @ y))
        rbar = jnp.sqrt(state["residual"] + jnp.sum(state["rhs"] ** 2))
        norm = jnp.sqrt(state["frobenius"] + lam * c * b)
        ratio = error / (norm * rbar + jnp.finfo(dtype).tiny)

        # The last block has no block ahead of it, and so no test
        defined = jnp.isfinite(ratio) & (c < n_blocks)
        return state, jnp.where(defined, ratio, jnp.inf)

    sizes = set()

    @functools.lru_cache(maxsize=None)
    def finish(q):
        """Compile the decomposition of B_q, padded with zeros to q_max."""
        sizes.add(q)

        @jax.jit
        def run(U, V, B):
            """Decompose B_q and rotate its singular vectors back."""
            Ub, sigma, Vbt = jnp.linalg.svd(B[:q + b, :q], full_matrices=False)
            pad = q_max - q
            return Factorisation(
                sigma=jnp.pad(sigma, (0, pad)),
                U=jnp.pad(U[:, :q + b] @ Ub, ((0, 0), (0, pad))),
                Vt=jnp.pad(Vbt @ V[:, :q].T, ((0, pad), (0, 0))))
        return run

    return start, advance, test_start, test_step, finish, sizes


def golub_kahan(J, r, lam_ref, key, *, block, tol, q_start=None, fixed_q=None,
                reuse_factor=1.1, bucket=250):
    """Factorise J with the smallest q that passes the test at lam_ref.

    The test is first made at q_start, since the q an iteration needs is close
    to the q of the iteration before. The final q is rounded up to a multiple
    of bucket, itself a whole number of blocks, or to a size already compiled
    within reuse_factor of it, so that only a few decompositions are ever
    compiled.

    With fixed_q the bidiagonalisation always runs to that size, and the test
    is only reported.

    Returns the factorisation and a dictionary with the size q used, the size
    q_needed that passed the test, and whether the test passed.
    """
    m, n = J.shape
    full = min(m, n)
    q_max = full if fixed_q is None else -(-fixed_q // block) * block
    if fixed_q is None and full % block:
        # Use the largest block size up to block that tiles the whole space
        block = next((d for d in range(block, block // 2, -1) if full % d == 0),
                     block)
    if fixed_q is not None or full % block:
        q_max = max(block, min(q_max, n, m - block) // block * block)
    complete = fixed_q is None and q_max == full
    start, advance, test_start, test_step, finish, sizes = kernels(
        m, n, q_max, block, str(J.dtype))

    U, V, B, rhs = start(J, r, key)
    lam = jnp.asarray(max(float(lam_ref), 0.0), J.dtype)
    test = test_start(B, rhs)

    # Grow one block at a time until the test passes
    n_blocks = q_max // block
    first_test = max(block, q_start or 0)
    c, ratio, passed = 0, float("inf"), False
    while c < n_blocks and not passed:
        c += 1
        U, V, B = advance(J, U, V, B, jnp.asarray(c))
        test, ratio_c = test_step(test, B, jnp.asarray(c), lam)
        if fixed_q is not None:
            ratio = float(ratio_c) if c == n_blocks - 1 else ratio
        elif c * block >= first_test:
            ratio = float(ratio_c)
            passed = ratio <= tol

    if fixed_q is not None:
        info = dict(q=q_max, q_needed=q_max, passed=ratio <= tol, lam_ref=float(lam))
        return finish(q_max)(U, V, B), info

    # The whole space is exact, whatever the test says
    passed = passed or (complete and c == n_blocks)
    q_needed = c * block

    # Round q up to a size worth compiling, and run the remaining blocks
    bucket = min(q_max, max(block, bucket // block * block))
    q = min(q_max, -(-q_needed // bucket) * bucket)
    reusable = [size for size in sizes if q <= size <= reuse_factor * q]
    q = min(reusable) if reusable else q
    while c * block < q:
        c += 1
        U, V, B = advance(J, U, V, B, jnp.asarray(c))
    info = dict(q=q, q_needed=q_needed, passed=passed, lam_ref=float(lam))
    return finish(q)(U, V, B), info


@jax.jit
def fidelity(factorisation, J, r, lam):
    """Return the normal-equation residual of the step at lam, relative to |J^T r|.

    The backward-error test runs on the recurrence and cannot see the rounding
    error of the bidiagonalisation itself. This measures the step against J.
    """
    sigma, U, Vt = factorisation
    y = -(sigma * (U.T @ r) * safe_inverse(sigma ** 2 + lam)) @ Vt
    residual = jnp.linalg.norm(J.T @ (r + J @ y) + lam * y)
    floor = 64 * jnp.finfo(J.dtype).eps * jnp.max(sigma) ** 2 * jnp.linalg.norm(y)
    gradient = jnp.linalg.norm(J.T @ r)
    return jnp.maximum(residual - floor, 0.0) / jnp.maximum(
        gradient, jnp.finfo(J.dtype).tiny)
