"""Implement the choice of batch sizes.

The model is built, and the trial steps are measured, one batch of points at
a time. A larger batch is faster until it no longer fits in the memory of the
device, so by default each condition takes the largest size that divides its
points and fits.
"""

import gc
import re
from math import prod

import jax

# Points per batch when the device does not report its memory
UNMEASURED_LIMIT = 4096


def out_of_memory(error):
    """Report whether an exception is the device running out of memory.

    Not every such failure says so: a matrix product whose workspace does not
    fit fails to initialise BLAS, and a transform that does not fit fails to
    make its cuFFT plan.
    """
    text = f"{type(error).__name__}: {error}".lower()
    return any(token in text for token in (
        "resource_exhausted", "resource exhausted", "out of memory",
        "failed to allocate", "memory allocation",
        "failed to initialize blas support", "cufft", "fft_plan"))


def free_memory(safety=0.7):
    """Return the bytes a program may claim, or None if the device won't say."""
    try:
        stats = jax.local_devices()[0].memory_stats()
        return int(safety * (stats["bytes_limit"] - stats.get("bytes_in_use", 0)))
    except Exception:
        return None


# A transform in the text of a compiled program: its type, shape and length
FFT = re.compile(r"=\s*(?P<type>[a-z]+\d+)\[(?P<shape>[\d,]*)\][^=]*?\sfft\(.*?"
                 r"fft_type=(?P<kind>\w+).*?fft_length=\{(?P<length>[\d,]+)\}")


def footprint(compiled):
    """Return the bytes a compiled program needs, or None if unknown.

    The work area of a transform is claimed when the program runs and is not
    part of the memory analysis, so it is counted from the program text.
    """
    try:
        memory = compiled.memory_analysis()
        total = (memory.temp_size_in_bytes + memory.output_size_in_bytes
                 + memory.argument_size_in_bytes)
        for fft in FFT.finditer(compiled.as_text()):
            shape = [int(s) for s in fft["shape"].split(",") if s]
            lengths = [int(s) for s in fft["length"].split(",")]
            batch = prod(shape[:len(shape) - len(lengths)])
            real_bytes = 4 if fft["type"] in ("f32", "c64") else 8
            copies = 4 if fft["kind"] in ("FFT", "IFFT") else 2
            total += copies * batch * prod(lengths) * real_bytes
        return int(total)
    except Exception:
        return None


def largest_batch(n, trial, start=1024):
    """Return the largest size dividing n whose trial fits in memory.

    trial(size) returns a compiled function with its arguments. Each size is
    compiled first, and skipped without running when its footprint exceeds
    the memory that is free: a program that fails part-way can leave memory
    stranded.
    """
    sizes = [size for size in range(1, n + 1) if n % size == 0]
    budget = free_memory()
    if budget is None:
        return max(size for size in sizes if size <= UNMEASURED_LIMIT)

    def fits(size):
        """Report whether one size fits, and the bytes it needs if known."""
        function, args, kwargs = trial(size)
        need = footprint(function.lower(*args, **kwargs).compile())
        if need is not None and need > budget:
            return False, need
        try:
            jax.block_until_ready(function(*args, **kwargs))
            return True, need
        except Exception as error:
            if not out_of_memory(error):
                raise
            jax.clear_caches()
            return False, need
        finally:
            gc.collect()

    # Search down from the start if it does not fit, and up if it does
    i = max(i for i, size in enumerate(sizes) if size <= start)
    fitted, need = fits(sizes[i])
    while not fitted:
        if i == 0:
            raise MemoryError("a batch of one point does not fit in memory")
        i -= 1
        fitted, need = fits(sizes[i])
    while i + 1 < len(sizes) and not (
            need is not None and need * sizes[i + 1] / sizes[i] > 0.9 * budget):
        fitted, need = fits(sizes[i + 1])
        if not fitted:
            break
        i += 1
    return sizes[i]
