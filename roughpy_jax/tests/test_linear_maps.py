from itertools import product
from math import prod

import numpy as np
import pytest
from numpy.typing import ArrayLike

import roughpy_jax as rpj
from roughpy_jax.linear_maps import tensor_lift

SEED = 12345


def word_offset(word: tuple, width: int) -> int:
    """Offset of a word within its degree block: base-width, first letter most significant."""
    offset = 0
    for letter in word:
        offset = offset * width + letter
    return offset


def reference_tensor_lift(
    in_tensor: rpj.FreeTensor, matrix: ArrayLike
) -> rpj.FreeTensor:
    """
    Test reference: lift a linear map by looping over words.

    A linear map ``A: U -> V`` is a ``dim V x dim U`` matrix. Its lift to the
    tensor algebra applies ``A ⊗ ... ⊗ A`` (k factors) to the degree-k part
    and leaves the degree-zero scalar unchanged.

    Each input word maps to every output word with coefficient the product of
    ``A[out_letter, in_letter]`` over positions.

    Looping over all ``m^k x w^k`` word pairs is only practical for tiny widths
    and depths, but it is the definition written out, which makes it a clear
    reference implementation. An equivalent reference could use ``np.kron``;
    production instead applies A along each tensor axis without forming A^⊗k.
    """
    in_basis = in_tensor.basis
    in_data = np.asarray(in_tensor.data)
    matrix = np.asarray(matrix, dtype=in_data.dtype)

    # A maps the input generators (columns) to the output generators (rows).
    if matrix.ndim != 2 or matrix.shape[1] != in_basis.width:
        raise ValueError(
            f"matrix must have shape (out_width, {in_basis.width}), got {matrix.shape}"
        )

    out_basis = rpj.TensorBasis(matrix.shape[0], in_basis.depth)
    out_data = np.zeros(out_basis.size(), dtype=in_data.dtype)

    # Degree zero is the scalar/unit, which the lift fixes.
    out_data[0] = in_data[0]

    in_width, out_width = in_basis.width, out_basis.width

    for degree in range(1, in_basis.depth + 1):
        in_begin, in_end = in_basis.degree_begin[degree : degree + 2]
        out_begin, out_end = out_basis.degree_begin[degree : degree + 2]
        in_block = in_data[in_begin:in_end]
        out_block = out_data[out_begin:out_end]  # view, written in place

        for in_word in product(range(in_width), repeat=degree):
            for out_word in product(range(out_width), repeat=degree):
                # Each input word contributes to each output word by the product
                # of A[out_letter, in_letter] over all positions.
                coeff = prod(
                    matrix[o, i] for o, i in zip(out_word, in_word, strict=True)
                )
                out_block[word_offset(out_word, out_width)] += (
                    coeff * in_block[word_offset(in_word, in_width)]
                )

    return rpj.FreeTensor(out_data, out_basis)


def labelled_tensor(width: int, depth: int) -> rpj.FreeTensor:
    """
    Tensor whose coefficients are their flat index + 10.

    Every value is non-zero and visibly a value rather than an index. Used where
    expected arrays are written out by hand.
    """
    basis = rpj.TensorBasis(width, depth)
    return rpj.FreeTensor(np.arange(basis.size(), dtype=np.float32) + 10, basis)


def random_tensor(width: int, depth: int, seed: int) -> rpj.FreeTensor:
    """Tensor with seeded random coefficients, for when values don't matter."""
    basis = rpj.TensorBasis(width, depth)
    data = np.random.default_rng(seed).standard_normal(basis.size())
    return rpj.FreeTensor(data.astype(np.float32), basis)


@pytest.fixture(
    params=[
        reference_tensor_lift,
        tensor_lift,
    ],
    ids=lambda f: f.__name__,
)
def lift_impl(request):
    """Each implementation under test, so contract tests run against all."""
    return request.param


def test_known_example_2_to_3(lift_impl):
    # Let A be the linear map R^2 -> R^3. Each column of `matrix` is the image
    # of one input generator:
    #       | 1 0 |
    #   A = | 2 1 |
    #       | 0 3 |
    #   A e0 = e0 + 2 e1
    #   A e1 = e1 + 3 e2
    matrix = np.array([[1, 0], [2, 1], [0, 3]], dtype=np.float32)
    in_tensor = labelled_tensor(2, 2)

    result = lift_impl(in_tensor, matrix)

    # Input coefficients by word:
    #   1: 10
    #   e0 e1: 11 12
    #   e00 e01 e10 e11: 13 14 15 16, i.e. X = [[13, 14], [15, 16]]
    #
    # Degree 1 is A @ [11, 12].
    #
    # At degree 2, the lift of A is A ⊗ A, which maps each letter independently.
    # Here A ⊗ A is the Kronecker product:
    #   A ⊗ A = [[1*A, 0*A], [2*A, 1*A], [0*A, 3*A]]
    # which acts position-wise on each degree-2 word: e00, e01, e10, e11.
    # For example, for e01:
    #   (A ⊗ A)(e0 ⊗ e1) = (A e0) ⊗ (A e1)
    #                    = (e0 + 2 e1) ⊗ (e1 + 3 e2)
    #                    = e01 + 3 e02 + 2 e11 + 6 e12
    # X contains the actual degree-2 coefficients. Applying the lift to X and
    # summing the contributions from all input words gives
    #   Y[i,k] = sum_{j,l} A[i,j] A[k,l] X[j,l]
    #
    # If we were working at degree 3, the same idea gives the lift A ⊗ A ⊗ A:
    #   Y[i,k,m] = sum_{j,l,n} A[i,j] A[k,l] A[m,n] X[j,l,n]
    # In general, degree k uses k copies of A.
    degree_0 = [10]
    degree_1 = [11, 34, 36]
    degree_2 = [13, 40, 42, 41, 126, 132, 45, 138, 144]
    expected = np.array(degree_0 + degree_1 + degree_2, dtype=np.float32)

    assert result.basis.width == 3
    assert result.basis.depth == 2
    np.testing.assert_array_equal(result.data, expected)


def test_wrong_matrix_shape_raises(lift_impl):
    # Width-2 input needs a matrix with 2 columns.
    in_tensor = random_tensor(2, 2, seed=SEED)

    with pytest.raises(ValueError):
        lift_impl(in_tensor, np.ones((3, 3), dtype=np.float32))
