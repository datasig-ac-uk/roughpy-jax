"""
Embed tensors by mapping their generators.

A generator map describes how the degree-one generators of an input tensor
algebra map to those of an output tensor algebra. ``gen_map[j]`` is the output
generator corresponding to input generator ``j``, or ``UNMAPPED`` if that
generator maps to zero. Mapped generators must be distinct.

The map is lifted to the whole tensor algebra by applying it independently to
each letter of every tensor word. For example, if generators ``0 -> 2`` and
``1 -> 0``, then the word ``(0, 1, 0)`` maps to ``(2, 0, 2)``. Any word
containing an unmapped generator maps to zero. Degree zero is unchanged.

The implementation works degree by degree. A degree-k coefficient block is
reshaped into a k-dimensional array, with one axis for each letter of a word.
The inverse of the generator map is used to gather the appropriate input
coefficients along each axis, filling any output generators outside the
image with zeros, and this is flattened and concatenated into tensor storage.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from roughpy_jax.bases import TensorBasis
from roughpy_jax.dense_algebra import DenseTensor
from roughpy_jax.ops import _batched_fallback_wrapper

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


def _tensor_embedding_single(
    arg_data: jax.Array,
    *,
    width: int,
    depth: int,
    degree_begin: np.ndarray,
    inv: np.ndarray,
) -> tuple[jax.Array]:
    """
    Lift a generator map to one unbatched tensor.

    A generator map specifies where each degree-one basis element goes. Lifting
    extends that map to the whole tensor algebra by applying it independently to
    every letter of every word. For example, if 0 -> 2 and 1 -> 0, then the word
    (0, 1, 0) maps to (2, 0, 2). A word containing an unmapped generator maps
    to zero, while the degree-zero scalar is unchanged.

    This function is shaped like an op fallback: one 1-D data array in, static
    keyword args, a tuple out. Batching is added by ``_batched_fallback_wrapper``.

    Degree ``k`` of the lift is ``P (x) ... (x) P`` with ``P`` the
    ``out_width x width`` matrix of the generator map. So each degree block is
    reshaped to ``(width,) * k`` and ``P`` is applied one axis at a time. As
    the map is injective, ``P`` along one axis is a gather by ``inv``. Index
    arrays therefore have length ``out_width``, whatever the tensor size.

    Output letters outside the image (``inv == UNMAPPED``) are sent to the
    out-of-range index ``width``, which ``mode="fill"`` turns into zero.
    """
    safe_inv = np.where(inv == UNMAPPED, width, inv)
    blocks = [arg_data[:1]]  # degree 0 is unchanged

    # depth and the block ndim are static, so these loops unroll under jit.
    for degree in range(1, depth + 1):
        # Reshape the flat degree-k block into k axes, one for each letter
        # position in a word. For example, degree 2 becomes a width x width
        # array where block[i, j] is the coefficient of the word (i, j).
        begin, end = int(degree_begin[degree]), int(degree_begin[degree + 1])
        block = arg_data[begin:end].reshape((width,) * degree)

        # Apply the generator map independently to each letter position.
        # jnp.take gathers entries along the selected axis. safe_inv says
        # which input generator supplies each output generator; entries equal
        # to `width` are out of range and therefore become zero via mode="fill".
        for axis in range(degree):
            block = jnp.take(
                block,
                safe_inv,
                axis=axis,
                mode="fill",
                fill_value=0,
            )

        # Convert the multidimensional degree block back to the tensor's
        # one-dimensional flat storage.
        blocks.append(block.ravel())

    # Reassemble degree 0, degree 1, ..., degree `depth` into one flat tensor.
    return (jnp.concatenate(blocks),)


def tensor_embedding(
    tensor: DenseTensor, gen_map: Sequence[int], out_width: int
) -> DenseTensor:
    """
    Lift a map on generators to a map of tensor algebras.

    ``gen_map[i]`` gives the output generator corresponding to input generator
    ``i``. The map is extended ("lifted") to arbitrary tensor words by applying
    the same generator map independently to each letter.

    For example, with ``gen_map=[2, 0]`` and ``out_width=3``, the generators map as::

        generator 0 -> generator 2
        generator 1 -> generator 0

    Lifting extends this rule to tensor words by mapping each letter independently::

        word (0,)       -> (2,)
        word (1,)       -> (0,)
        word (0, 1)     -> (2, 0)
        word (1, 0, 1)  -> (0, 2, 0)

    Then the resulting tensor is stored by concatenating the coefficient blocks for
    degree zero, degree one, and so on up to the original tensor depth.

    ``UNMAPPED`` may be used for a partial map. Any word containing an unmapped
    generator is then sent to zero. This allows the output width to be smaller
    than the input width. The degree-zero coefficient (the scalar/unit) is always
    preserved.

    The map must be injective on its mapped generators: two input generators
    cannot map to the same output generator. Tensor depth and any batch dimensions
    are preserved.

    Usage, embedding a width-2 tensor into width 3 and dropping generator 1::

        x = rpj.DenseFreeTensor(data, rpj.TensorBasis(2, depth))
        y = rpj.tensor_embedding(x, gen_map=[2, rpj.UNMAPPED], out_width=3)
        # y.basis == rpj.TensorBasis(3, depth)

    :param tensor: Input tensor, possibly batched.
    :param gen_map: Output generator for each input generator, or ``UNMAPPED``.
    :param out_width: Width of the output tensor basis.
    :return: Tensor of the same type over ``TensorBasis(out_width, depth)``.
    """
    in_basis = tensor.basis
    gmap = _validate_gen_map(gen_map, in_basis.width, out_width)
    out_basis = TensorBasis(out_width, in_basis.depth)

    embed = _batched_fallback_wrapper(_tensor_embedding_single)
    (out_data,) = embed(
        tensor.data,
        width=in_basis.width,
        depth=in_basis.depth,
        degree_begin=in_basis.degree_begin,
        inv=_invert_gen_map(gmap, out_width),
    )

    return type(tensor)(out_data, out_basis)
