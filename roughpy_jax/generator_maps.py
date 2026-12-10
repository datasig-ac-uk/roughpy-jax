"""
Index tables for lifting generator maps to tensor algebras.

A generator map is a length-``in_width`` sequence ``gen_map`` where
``gen_map[j]`` is the output generator that input generator ``j`` is sent to,
or ``-1`` if ``j`` is sent to zero. Mapped entries must be distinct (the map is
injective on its domain).

Because the generator map is injective on its domain, each output word has at
most one source word. This allows the lifted map to be implemented as a gather:
``out[i] = x[src[i]]`` where ``src[i] >= 0``, and ``out[i] = 0`` otherwise.
"""

from collections.abc import Sequence

import numpy as np

UNMAPPED = -1


def _validate_gen_map(
    gen_map: Sequence[int], in_width: int, out_width: int
) -> np.ndarray:
    """
    Check ``gen_map`` and return it as an integer array.

    ``gen_map[j]`` is the output generator to which input generator ``j`` maps,
    or ``UNMAPPED`` if that generator maps to zero.

    :raises ValueError: if the length is not ``in_width``, an entry is neither
        ``UNMAPPED`` nor in ``[0, out_width)``, or two entries map to the same
        output generator.
    """
    # An empty list converts to float64, so only check the dtype of non-empty maps.
    gmap = np.asarray(gen_map)
    if gmap.size and not np.issubdtype(gmap.dtype, np.integer):
        raise TypeError(f"gen_map entries must be integers, got dtype {gmap.dtype}")

    gmap = gmap.astype(np.int64, copy=False)
    if gmap.shape != (in_width,):
        raise ValueError(
            f"gen_map must have length in_width={in_width}, got shape {gmap.shape}"
        )

    # Several generators may be UNMAPPED, so check range and injectivity on
    # the mapped entries only.
    mapped = gmap[gmap != UNMAPPED]
    if np.any((mapped < 0) | (mapped >= out_width)):
        raise ValueError(f"gen_map entries must be {UNMAPPED} or in [0, {out_width})")

    if np.unique(mapped).size != mapped.size:
        raise ValueError("gen_map must be injective on mapped generators")

    return gmap


def _invert_gen_map(gmap: np.ndarray, out_width: int) -> np.ndarray:
    """
    Return ``inv`` with ``inv[gmap[j]] = j``, and ``UNMAPPED`` outside the image.

    ``gmap`` must already be validated, so the inverse is well defined.

    The inverse lets the tensor embedding be expressed as a gather: each output
    generator either identifies the input generator from which to gather, or is
    ``UNMAPPED`` and therefore filled with zero. This keeps the index array to
    ``out_width`` entries rather than constructing indices for every tensor word.
    """
    inv = np.full(out_width, UNMAPPED, dtype=np.int64)
    (domain,) = np.nonzero(gmap != UNMAPPED)
    inv[gmap[domain]] = domain
    return inv
