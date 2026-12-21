from itertools import product
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import ArrayLike

import roughpy_jax as rpj
from roughpy_jax.generator_maps import UNMAPPED, tensor_embedding
from roughpy_jax.intervals import IntervalType, Partition, RealInterval
from roughpy_jax.linear_maps import tensor_lift, tensor_scale_lift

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


def random_tensor(
    width: int, depth: int, seed: int, dtype=np.float32
) -> rpj.FreeTensor:
    """Tensor with seeded random coefficients, for when values don't matter."""
    basis = rpj.TensorBasis(width, depth)
    data = np.random.default_rng(seed).standard_normal(basis.size())
    return rpj.FreeTensor(data.astype(dtype), basis)


def random_matrix(
    out_width: int, in_width: int, seed: int, dtype=np.float32
) -> np.ndarray:
    """Matrix of a random linear map R^in_width -> R^out_width."""
    data = np.random.default_rng(seed).standard_normal((out_width, in_width))
    return data.astype(dtype)


def assert_tensors_close(actual: rpj.FreeTensor, expected: rpj.FreeTensor):
    """Same basis and coefficients equal up to float32 rounding."""
    assert actual.basis.width == expected.basis.width
    assert actual.basis.depth == expected.basis.depth
    np.testing.assert_allclose(actual.data, expected.data, rtol=1e-5, atol=1e-5)


def path_signature(increments: np.ndarray, depth: int) -> rpj.FreeTensor:
    """
    Signature of the piecewise linear path with the given increments.

    As in test_embedding_commutes_with_signature, each straight segment is
    one abelian piece of a stream over [k, k+1).
    """
    n_pieces, width = increments.shape
    lie_basis = rpj.LieBasis(width, depth)

    # A straight segment's log-signature contains only its degree-one
    # displacement; higher-degree Lie-bracket coordinates are zero.
    data = np.zeros((n_pieces, lie_basis.size()), dtype=np.float32)
    data[:, :width] = increments

    partition = Partition([float(k) for k in range(n_pieces + 1)], IntervalType.ClOpen)
    stream = rpj.piecewise_abelian_stream_from_data(rpj.Lie(data, lie_basis), partition)
    return rpj.signature(
        stream, RealInterval(0.0, float(n_pieces), IntervalType.ClOpen)
    )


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


@pytest.mark.parametrize("width", [1, 2, 3])
def test_identity(lift_impl, width):
    # T(I) = I: the identity map on generators lifts to the identity on
    # every degree, because I ⊗ ... ⊗ I = I.
    in_tensor = random_tensor(width, 3, seed=SEED)
    identity = np.eye(width, dtype=np.float32)

    result = lift_impl(in_tensor, identity)

    assert_tensors_close(result, in_tensor)


@pytest.mark.parametrize("in_width, out_width", [(2, 3), (3, 2)])
def test_homomorphism(lift_impl, in_width, out_width):
    # T(A)(x y) = T(A)(x) T(A)(y): the lifted map preserves the tensor product.
    #
    # On words: T(A)(e_u ⊗ e_v) = T(A)(e_u) ⊗ T(A)(e_v), because A acts on
    # each letter independently. Linearity extends this to all tensors.
    #
    # Both sides use the same depth. Truncation is safe because T(A) keeps
    # each degree in place, and (x y)_k = sum_{i+j=k} x_i y_j only uses
    # degrees <= k, so nothing dropped by truncation is needed.
    depth = 3
    x = random_tensor(in_width, depth, seed=SEED)
    y = random_tensor(in_width, depth, seed=SEED + 1)
    matrix = random_matrix(out_width, in_width, seed=SEED + 2)

    lift_of_product = lift_impl(rpj.ft_mul(x, y), matrix)
    product_of_lifts = rpj.ft_mul(lift_impl(x, matrix), lift_impl(y, matrix))

    assert_tensors_close(lift_of_product, product_of_lifts)


def test_composition(lift_impl):
    # T(B A) = T(B) ∘ T(A) for A: U -> V and B: V -> W.
    #
    # Degree k: (B A)^{⊗k} = B^{⊗k} A^{⊗k}, because the Kronecker product
    # satisfies (B ⊗ B)(A ⊗ A) = (B A) ⊗ (B A).
    #
    # Three different widths (2 -> 3 -> 4) so a transposed matrix or a
    # swapped width would show up as a shape error.
    u_width, v_width, w_width = 2, 3, 4
    x = random_tensor(u_width, 3, seed=SEED)
    a = random_matrix(v_width, u_width, seed=SEED + 1)
    b = random_matrix(w_width, v_width, seed=SEED + 2)

    lift_of_composite = lift_impl(x, b @ a)
    composite_of_lifts = lift_impl(lift_impl(x, a), b)

    assert_tensors_close(lift_of_composite, composite_of_lifts)


def test_batched_matches_each_element(rpj_batch):
    # Production only: the reference handles one tensor at a time.
    #
    # Batch axes lead, so the letter axes of each degree block are offset by
    # the number of batch axes. rpj_batch covers no batch (), an empty batch
    # (0,), and one, two and three batch axes.
    in_basis = rpj.TensorBasis(2, 3)
    data = rpj_batch.rng_uniform(-1.0, 1.0, in_basis.size(), np.float32)
    in_tensor = rpj.FreeTensor(data, in_basis)
    matrix = random_matrix(3, 2, seed=SEED)

    result = tensor_lift(in_tensor, matrix)

    out_basis = rpj.TensorBasis(3, 3)
    assert result.data.shape == (*rpj_batch.shape, out_basis.size())

    # Lift each element of the batch on its own and compare.
    flat_in = np.asarray(data).reshape(-1, in_basis.size())
    flat_out = np.asarray(result.data).reshape(-1, out_basis.size())
    for element_in, element_out in zip(flat_in, flat_out, strict=True):
        expected = reference_tensor_lift(rpj.FreeTensor(element_in, in_basis), matrix)
        assert_tensors_close(rpj.FreeTensor(element_out, out_basis), expected)


@pytest.mark.parametrize("scalar", [0.0, 1.0, -1.0, 2.5])
def test_scale_matches_dense_lift(scalar):
    # T(λI)(x) = sum_k λ^k x_k: scaling each letter by λ scales a degree-k
    # word by λ^k. tensor_scale must agree with the dense lift of λI.
    width = 2
    in_tensor = random_tensor(width, 3, seed=SEED)
    matrix = scalar * np.eye(width, dtype=np.float32)

    result = tensor_scale_lift(in_tensor, scalar)

    assert_tensors_close(result, tensor_lift(in_tensor, matrix))


def test_scale_by_zero_keeps_only_degree_0():
    # λ = 0: λ^0 = 1 keeps the scalar part, λ^k = 0 clears every degree k >= 1.
    in_tensor = labelled_tensor(2, 3)

    result = tensor_scale_lift(in_tensor, 0.0)

    expected = np.zeros_like(in_tensor.data)
    expected[0] = in_tensor.data[0]
    np.testing.assert_array_equal(result.data, expected)


def test_scale_known_example():
    # Width 2, depth 2, λ = 2: degree 0 x1, degree 1 x2, degree 2 x4.
    #   1: 10
    #   e0 e1: 11 12
    #   e00 e01 e10 e11: 13 14 15 16
    in_tensor = labelled_tensor(2, 2)

    result = tensor_scale_lift(in_tensor, 2.0)

    expected = np.array([10, 22, 24, 52, 56, 60, 64], dtype=np.float32)
    np.testing.assert_array_equal(result.data, expected)


def test_scale_non_scalar_raises():
    in_tensor = random_tensor(2, 2, seed=SEED)

    with pytest.raises(ValueError):
        tensor_scale_lift(in_tensor, np.ones(2, dtype=np.float32))


@pytest.mark.parametrize("in_width, out_width", [(2, 3), (3, 2)])
def test_signature(lift_impl, in_width, out_width):
    # S(A X) = T(A)(S(X)): mapping the path by A before taking its signature
    # gives the same result as lifting A onto the signature afterwards.
    #
    # Each degree-k signature term contains k increments. Mapping the path sends
    # each increment dX -> A dX, so its degree-k signature is transformed by
    # A ⊗ ... ⊗ A, exactly T(A) at degree k.
    depth = 3
    n_pieces = 4
    increments = (
        np.random.default_rng(SEED)
        .standard_normal((n_pieces, in_width))
        .astype(np.float32)
    )
    matrix = random_matrix(out_width, in_width, seed=SEED + 1)

    # Row-vector increments, so A dX for each row is increments @ A^T.
    signature_of_mapped_path = path_signature(increments @ matrix.T, depth)
    lift_of_signature = lift_impl(path_signature(increments, depth), matrix)

    assert_tensors_close(signature_of_mapped_path, lift_of_signature)


@pytest.mark.parametrize("in_width, out_width", [(2, 3), (3, 2)])
def test_exponential(lift_impl, in_width, out_width):
    # T(A)(exp x) = exp(T(A)(x)) for x a Lie element embedded as a tensor.
    #
    # exp x = sum_n x^n / n!, and T(A) is a linear homomorphism that fixes
    # the unit, so it passes through every power and therefore through exp.
    depth = 3
    lie_basis = rpj.LieBasis(in_width, depth)
    lie_data = np.random.default_rng(SEED).standard_normal(lie_basis.size())
    x = rpj.lie_to_tensor(rpj.Lie(lie_data.astype(np.float32), lie_basis))
    matrix = random_matrix(out_width, in_width, seed=SEED + 1)

    lift_of_exp = lift_impl(rpj.ft_exp(x), matrix)
    exp_of_lift = rpj.ft_exp(lift_impl(x, matrix))

    assert_tensors_close(lift_of_exp, exp_of_lift)


@pytest.mark.parametrize(
    "gen_map, out_width",
    [
        ([2, 0], 3),  # embedding 2 -> 3
        ([1, 2, 0], 3),  # permutation 3 -> 3
        ([1, UNMAPPED, 0], 2),  # partial map 3 -> 2
    ],
    ids=["embedding", "permutation", "partial"],
)
def test_matches_tensor_embedding(lift_impl, gen_map, out_width):
    # tensor_embedding lifts a map that sends each generator to one generator
    # (or to zero, for UNMAPPED). That is the special case of the linear lift
    # whose matrix has 0/1 entries, at most one 1 per column.
    #
    # For example, gen_map [2, 0] with out_width 3 is
    #       | 0 1 |
    #   P = | 0 0 |
    #       | 1 0 |
    # so P e0 = e2 and P e1 = e0, and word (0, 1) maps to (2, 0) in both.
    in_tensor = random_tensor(len(gen_map), 3, seed=SEED)

    # Column j is the image of input generator j: a single 1 in row gen_map[j],
    # or all zeros where gen_map[j] is UNMAPPED.
    matrix = np.zeros((out_width, len(gen_map)), dtype=np.float32)
    for j, target in enumerate(gen_map):
        if target != UNMAPPED:
            matrix[target, j] = 1

    lifted = lift_impl(in_tensor, matrix)
    embedded = tensor_embedding(in_tensor, gen_map, out_width)

    assert_tensors_close(lifted, embedded)


# ---------------------------------------------------------------------------
# Production-only: JAX transformations and gradients
# ---------------------------------------------------------------------------


def kron_lift_data(data: jax.Array, matrix: jax.Array, basis) -> jax.Array:
    """
    Differentiable test reference using explicit Kronecker powers.

    ``reference_tensor_lift`` provides an independent reference for values but
    is not JAX-differentiable, so this version is written in jnp to let JAX
    differentiate through A. It follows the mathematical definition directly:

        degree k block -> A^⊗k @ block.

    This is independent of the production mode-wise implementation, which
    never forms A^⊗k. It forms the Kronecker products explicitly, so it is
    only practical for the small tensors used in tests.
    """
    blocks = [data[:1]]  # degree 0 is unchanged
    kron_power = jnp.ones((1, 1), dtype=data.dtype)
    for degree in range(1, basis.depth + 1):
        kron_power = jnp.kron(kron_power, matrix)  # A^⊗degree
        begin, end = basis.degree_begin[degree : degree + 2]
        blocks.append(kron_power @ data[begin:end])
    return jnp.concatenate(blocks)


def test_jit_matches_eager(rpj_dtype):
    # JIT compilation should produce the same result as eager execution.
    x = random_tensor(2, 3, seed=SEED, dtype=rpj_dtype)
    matrix = random_matrix(3, 2, seed=SEED + 1, dtype=rpj_dtype)

    eager = tensor_lift(x, matrix)
    jitted = jax.jit(tensor_lift)(x, matrix)
    np.testing.assert_allclose(jitted.data, eager.data, rtol=1e-5, atol=1e-5)

    eager = tensor_scale_lift(x, 2.5)
    jitted = jax.jit(tensor_scale_lift)(x, 2.5)
    np.testing.assert_allclose(jitted.data, eager.data, rtol=1e-5, atol=1e-5)


def test_vmap_over_tensors_matches_batched():
    # Check JAX batching and tensor_lift's explicit batching work together.
    # Mapping axis 0 of (2, 3, size) means tensor_lift logically sees
    # (3, size), handling the inner batch axis while vmap handles the outer.
    # This should match passing both batch dimensions directly.
    basis = rpj.TensorBasis(2, 3)
    data = np.random.default_rng(SEED).standard_normal((2, 3, basis.size()))
    data = data.astype(np.float32)
    matrix = random_matrix(3, 2, seed=SEED + 1)

    def lift_data(d):
        return tensor_lift(rpj.FreeTensor(d, basis), matrix).data

    vmapped = jax.vmap(lift_data)(data)
    batched = tensor_lift(rpj.FreeTensor(data, basis), matrix).data
    np.testing.assert_allclose(vmapped, batched, rtol=1e-6)


def test_vjp_is_transpose(rpj_dtype):
    # With A fixed, tensor_lift is a linear map x -> M x, so its VJP maps an
    # output cotangent c back to M^T c.
    in_basis = rpj.TensorBasis(2, 2)
    out_basis = rpj.TensorBasis(3, 2)
    x = random_tensor(2, 2, seed=SEED, dtype=rpj_dtype)
    matrix = random_matrix(3, 2, seed=SEED + 1, dtype=rpj_dtype)
    cotangent = random_tensor(3, 2, seed=SEED + 2, dtype=rpj_dtype).data

    def lift_data(data):
        return tensor_lift(rpj.FreeTensor(data, in_basis), matrix).data

    _, vjp = jax.vjp(lift_data, x.data)
    (actual,) = vjp(cotangent)

    # Build the explicit matrix M from the reference implementation: applying
    # a linear map to each input basis vector gives the corresponding column of M.
    unit_vectors = np.eye(in_basis.size(), dtype=rpj_dtype)
    m = np.stack(
        [
            reference_tensor_lift(rpj.FreeTensor(e, in_basis), matrix).data
            for e in unit_vectors
        ],
        axis=1,
    )
    assert m.shape == (out_basis.size(), in_basis.size())
    np.testing.assert_allclose(actual, m.T @ cotangent, rtol=1e-5, atol=1e-5)


def test_grad_with_respect_to_matrix(rpj_dtype):
    # Check differentiation with respect to the map A. Since tensor_lift returns
    # an array, take its inner product with a fixed cotangent c to get the scalar
    # function <c, T(A)x> required by grad. Compare both its value and gradient
    # with the Kronecker reference implementation.
    x = random_tensor(2, 3, seed=SEED, dtype=rpj_dtype)
    matrix = random_matrix(3, 2, seed=SEED + 1, dtype=rpj_dtype)
    cotangent = random_tensor(3, 3, seed=SEED + 2, dtype=rpj_dtype).data

    def production(a):
        return jnp.vdot(cotangent, tensor_lift(x, a).data)

    def reference(a):
        # Differentiable equivalent of reference_tensor_lift, using explicit
        # Kronecker powers so JAX can differentiate through A.
        return jnp.vdot(cotangent, kron_lift_data(x.data, a, x.basis))

    value, grad = jax.value_and_grad(production)(matrix)
    expected_value, expected_grad = jax.value_and_grad(reference)(matrix)

    np.testing.assert_allclose(value, expected_value, rtol=1e-5)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("derivative", [jax.jacfwd, jax.jacrev], ids=["fwd", "rev"])
@pytest.mark.parametrize("scalar", [0.0, -1.5])
def test_scale_derivative(rpj_dtype, derivative, scalar):
    # Check both forward- and reverse-mode differentiation with respect to λ.
    # At degree k, the lift scales x_k by λ^k, whose derivative is
    # k λ^(k-1) x_k. Degree zero is independent of λ.
    #
    # λ = 0 also guards against NaN gradients from accidentally including
    # degree zero in a vectorised λ ** degrees implementation.
    x = random_tensor(2, 3, seed=SEED, dtype=rpj_dtype)
    basis = x.basis

    actual = derivative(lambda s: tensor_scale_lift(x, s).data)(
        jnp.asarray(scalar, dtype=rpj_dtype)
    )

    # Compute the expected derivative directly from d/dλ (λ^k x_k).
    expected = np.zeros(basis.size(), dtype=rpj_dtype)
    for degree in range(1, basis.depth + 1):
        begin, end = basis.degree_begin[degree : degree + 2]
        factor = degree * scalar ** (degree - 1)
        expected[begin:end] = factor * np.asarray(x.data[begin:end])

    assert not np.any(np.isnan(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
