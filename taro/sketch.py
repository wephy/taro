"""Implement the two sketches of the model.

DSGNAR never forms the Jacobian J of the residuals. It works with a small
dense model J~ = S_r J S_p instead. The residual sketch S_r compresses the
rows and is a CountSketch. The parameter sketch S_p compresses the columns
and is a subsampled randomised cosine transform (SRCT).
"""

import functools

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Parameter sketch: SRCT
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def dct_length(n):
    """Return the smallest 7-smooth integer that is at least n.

    The cosine transform is an FFT underneath, and an FFT is only fast when
    its length has small prime factors. A parameter count is as good as a
    random integer, so the transform is zero-padded to the next smooth length.
    """
    best = 1 << (n - 1).bit_length()

    def search(i, value):
        """Try every product of the remaining primes that reaches n."""
        nonlocal best
        if value >= n:
            best = min(best, value)
        elif i < 4:
            prime = (2, 3, 5, 7)[i]
            while value < n * prime:
                search(i + 1, value)
                value *= prime

    search(0, 1)
    return best


def srct(key, n_params, parameter_sketch, dtype):
    """Draw a parameter sketch S_p with parameter_sketch columns.

    The sketch is three arrays: a random sign for each parameter, a random
    permutation of the parameters, and the outputs of the cosine transform
    that are kept.
    """
    k_signs, k_perm, k_kept = jax.random.split(key, 3)
    signs = jax.random.choice(k_signs, jnp.array([-1.0, 1.0], dtype), (n_params,))
    perm = jax.random.permutation(k_perm, n_params)
    kept = jax.random.choice(k_kept, dct_length(n_params), (parameter_sketch,),
                             replace=False)
    return signs, perm, kept


def dct(x, n):
    """Apply the orthonormal DCT-II of length n along the last axis.

    This is Makhoul's method: reorder the input, take a real FFT of half the
    spectrum, and recover the rest by symmetry. It moves half the memory of a
    complex FFT, and the transform is the cost of the parameter sketch.
    """
    x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])])
    v = jnp.concatenate([x[..., ::2], x[..., 1::2][..., ::-1]], axis=-1)
    V = jnp.fft.rfft(v, axis=-1)

    # Recover the full spectrum from the half that rfft returns
    k = jnp.arange(n)
    mirror = k <= n // 2
    V = V[..., jnp.where(mirror, k, n - k)]
    V = jnp.where(mirror, V, jnp.conj(V))

    twiddle = jnp.exp(-0.5j * jnp.pi * k.astype(x.dtype) / n)
    scale = jnp.where(k == 0, 4.0, 2.0).astype(x.dtype) * n
    return 2.0 * jnp.real(V * twiddle) / jnp.sqrt(scale)


def sketch_parameters(J, sketch):
    """Return J S_p for rows J of shape (n_rows, n_params)."""
    signs, perm, kept = sketch
    J = (J * signs)[:, perm]
    return dct(J, dct_length(signs.shape[0]))[:, kept]


def lift(y, sketch):
    """Return the parameter step p = S_p y of a step y in sketch coordinates.

    The transform is orthonormal, so S_p has orthonormal columns and a step
    keeps its length, up to the zero-padding of dct_length.
    """
    signs, perm, kept = sketch
    n_params = signs.shape[0]
    v = jnp.zeros((dct_length(n_params),), y.dtype).at[kept].set(y)
    v = jax.scipy.fft.idct(v, type=2, norm="ortho")[:n_params]
    return jnp.zeros_like(v).at[perm].set(v) * signs


# ---------------------------------------------------------------------------
# Residual sketch: CountSketch
# ---------------------------------------------------------------------------

def hashes(key, n_rows, residual_sketch, dtype):
    """Draw the sign and the bucket of every row for one hash."""
    k_signs, k_buckets = jax.random.split(key)
    signs = jax.random.rademacher(k_signs, (n_rows,), dtype)
    buckets = jax.random.randint(k_buckets, (n_rows,), 0, residual_sketch)
    return signs, buckets


def count_sketch(key, residual_sketch, n_hashes, r, J=None):
    """Return S_r r, and S_r J when J is given, for one batch of rows.

    Each hash sends every row, with a random sign, to a random bucket. The
    n_hashes hashes are summed and scaled by 1 / sqrt(n_hashes).
    """
    scale = 1.0 / jnp.sqrt(n_hashes)

    def one_hash(carry, hash_key):
        """Add the rows to their buckets under one hash."""
        r_acc, J_acc = carry
        signs, buckets = hashes(hash_key, r.shape[0], residual_sketch, r.dtype)
        signs = signs * scale
        r_acc += jax.ops.segment_sum(r * signs, buckets, residual_sketch)
        if J is not None:
            J_acc += jax.ops.segment_sum(J * signs[:, None], buckets,
                                         residual_sketch)
        return (r_acc, J_acc), None

    zero_r = jnp.zeros((residual_sketch,), r.dtype)
    zero_J = None if J is None else jnp.zeros((residual_sketch, J.shape[1]), r.dtype)
    (r_sketch, J_sketch), _ = jax.lax.scan(
        one_hash, (zero_r, zero_J), jax.random.split(key, n_hashes))
    return r_sketch, J_sketch


def sketch_residual(key, residual_sketch, n_hashes, r, rows_per_batch):
    """Return S_r r for a whole condition, through the sketch of its build.

    The build never stores S_r. It draws the hashes of each batch from a key
    that advances down the batches, so the same S_r is recovered by replaying
    that key over batches of the same size. The step correction needs this,
    to sketch residuals evaluated at displaced parameters.
    """
    def one_batch(carry, r_batch):
        """Sketch one batch with the next key of the build."""
        r_acc, key = carry
        key, batch_key = jax.random.split(key)
        r_sketch, _ = count_sketch(batch_key, residual_sketch, n_hashes, r_batch)
        return (r_acc + r_sketch, key), None

    zero = jnp.zeros((residual_sketch,), r.dtype)
    (r_sketch, _), _ = jax.lax.scan(one_batch, (zero, key),
                                    r.reshape(-1, rows_per_batch))
    return r_sketch
