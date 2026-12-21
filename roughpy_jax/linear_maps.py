"""
Lift linear maps to the tensor algebra.

A linear map ``A: U -> V`` is a ``dim V x dim U`` matrix acting on the
degree-one generators. Its lift ``T(A)`` applies ``A ⊗ ... ⊗ A`` (k factors)
to the degree-k part of a tensor and leaves the degree-zero scalar unchanged.

- ``tensor_lift(tensor, matrix)`` lifts a general matrix ``A``.
- ``tensor_scale_lift(tensor, scalar)`` lifts ``A = λI`` cheaply, by scaling
  the degree-k part by ``λ^k``.

Because the signature of a path ``X`` satisfies ``S(A X) = T(A)(S(X))``, these
transform a signature directly, without recomputing it from the path.

The implementation of ``tensor_lift`` works degree by degree, like ``generator_maps``. A degree-k
coefficient block is reshaped into a k-dimensional array, one axis for each
letter of a word, and ``A`` is contracted into each axis in turn. The Kronecker
power ``A^⊗k`` is never formed.
"""

import jax.numpy as jnp
from numpy.typing import ArrayLike

from roughpy_jax.bases import TensorBasis
from roughpy_jax.dense_algebra import DenseTensor


def tensor_lift(tensor: DenseTensor, matrix: ArrayLike) -> DenseTensor:
    """
    Lift a linear map on generators to the tensor algebra.

    A linear map

        f: R^n -> R^m

    on the generators induces a map on their tensor algebras, from input
    width n to output width m:

        f': T(R^n) -> T(R^m),

    by applying ``f`` to each tensor factor. For example,

        f'(e_i ⊗ e_j) = f(e_i) ⊗ f(e_j).

    ``matrix`` represents ``f`` with shape ``(out_width, in_width)``, where
    column ``j`` is the image of input generator ``j``.

    Degree zero is unchanged. The tensor depth and any batch dimensions are
    preserved. ``matrix`` may be traced, so it can be differentiated, batched
    with ``jax.vmap`` or passed to a jitted function as an ordinary argument.

    The signature of a mapped path is the lifted signature,
    ``S(A X) = T(A)(S(X))``. For example, to rotate a 2-D path by 45 degrees
    without recomputing its signature::

        theta = np.pi / 4
        rotation = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ])

        # sig is the signature of a 2-D path, e.g. from rpj.signature
        rotated_sig = rpj.tensor_lift(sig, rotation)

    :param tensor: Input tensor, possibly batched.
    :param matrix: Matrix of the linear map, shape ``(out_width, in_width)``.
    :return: Tensor of the same type over ``TensorBasis(out_width, depth)``.
    """
    in_basis = tensor.basis
    data = tensor.data
    matrix = jnp.asarray(matrix, dtype=data.dtype)

    # The comments below write A for ``matrix`` (the map f in the docstring).
    # A maps the input generators (columns) to the output generators (rows).
    if matrix.ndim != 2 or matrix.shape[1] != in_basis.width:
        raise ValueError(
            f"matrix must have shape (out_width, {in_basis.width}), got {matrix.shape}"
        )

    out_basis = TensorBasis(matrix.shape[0], in_basis.depth)

    # Batch axes lead and the tensor coefficients are the last axis, so the
    # letter axes of a reshaped block start after the batch axes.
    batch_shape = data.shape[:-1]
    n_batch_dims = len(batch_shape)

    blocks = [data[..., :1]]  # degree 0 is unchanged

    # Apply A as a mode-wise tensor-matrix product (n-mode product).
    # A degree-k block has one axis per letter of the word. Apply A to each
    # letter in turn, replacing an input-width axis with an output-width axis.
    # depth is static, so these loops unroll under jit.
    for degree in range(1, in_basis.depth + 1):
        # Reshape the flat degree-k block into k letter axes. For example,
        # degree 2 becomes (*batch, w, w) with block[..., i, j] the
        # coefficient of the word (i, j), degree 3 becomes (*batch, w, w, w)
        # for coefficients of the word (i, j, k), etc.
        begin, end = in_basis.degree_begin[degree : degree + 2]
        block = data[..., begin:end]
        block = block.reshape(batch_shape + (in_basis.width,) * degree)

        # A degree-k block has one axis per letter of the word. Apply A to each
        # letter in turn, replacing an input-width axis with an output-width axis.
        # For example, for degree 2 and a map R^2 -> R^3:
        #
        #     (*batch, 2, 2) -> (*batch, 3, 2) -> (*batch, 3, 3)
        #
        # tensordot contracts the chosen input-letter axis with matrix axis 1,
        # applying A along that axis: with every other index fixed, the vector
        # v along that axis becomes A v. It puts the new output-letter axis at
        # the end, so moveaxis restores it to the position of the letter it
        # replaced.
        #
        # After all k letter axes have been transformed,
        #
        #     block[..., i1, ..., ik] = sum_{j1..jk} A[i1, j1] ... A[ik, jk] X[..., j1, ..., jk]
        #
        # which is A^{⊗k} applied to the degree-k block, without constructing
        # the much larger Kronecker-product matrix explicitly. For degree 2
        # without batch, the block X becomes A X A^T.
        for letter in range(degree):
            axis = n_batch_dims + letter  # letter axes follow the batch axes
            block = jnp.tensordot(block, matrix, axes=(axis, 1))
            block = jnp.moveaxis(block, -1, axis)

        # Flatten the letter axes back to row-major flat storage, matching the
        # basis word order (the last letter changes most frequently). The size
        # is explicit because -1 cannot be inferred for an empty batch (0,).
        blocks.append(block.reshape((*batch_shape, out_basis.width**degree)))

    out_data = jnp.concatenate(blocks, axis=-1)
    return type(tensor)(out_data, out_basis)


def tensor_scale_lift(tensor: DenseTensor, scalar: ArrayLike) -> DenseTensor:
    """
    Lift scalar multiplication on generators to the tensor algebra.

    This is ``tensor_lift(tensor, scalar * I)`` without the matrix work. The
    map ``v -> λ v`` on generators lifts to multiplying each degree-k word by
    ``λ^k``, because every one of its k letters is scaled by ``λ``:

        T(λI)(x) = sum_k λ^k x_k.

    Degree zero is unchanged (``λ^0 = 1``), so ``λ = 0`` keeps only the
    scalar part. The basis, depth and any batch dimensions are preserved.

    For example, the signature of a path scaled by 2 is::

        scaled_sig = rpj.tensor_scale_lift(sig, 2.0)

    :param tensor: Input tensor, possibly batched.
    :param scalar: The scalar ``λ``, a single value (not batched).
    :return: Tensor of the same type and basis.
    """
    basis = tensor.basis
    data = tensor.data
    scalar = jnp.asarray(scalar, dtype=data.dtype)

    if scalar.ndim != 0:
        raise ValueError(f"scalar must be a single value, got shape {scalar.shape}")

    blocks = [data[..., :1]]  # degree 0 is unchanged

    # depth is static, so this loop unrolls under jit.
    for degree in range(1, basis.depth + 1):
        begin, end = basis.degree_begin[degree : degree + 2]
        factor = scalar**degree
        blocks.append(factor * data[..., begin:end])

    out_data = jnp.concatenate(blocks, axis=-1)
    return type(tensor)(out_data, basis)
