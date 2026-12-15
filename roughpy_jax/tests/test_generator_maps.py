from collections.abc import Sequence
from itertools import product

import jax
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import roughpy_jax as rpj
from roughpy_jax.generator_maps import UNMAPPED, tensor_embedding
from roughpy_jax.intervals import IntervalType, Partition, RealInterval

# Fixed seed: tests need repeatable values, not randomness.
SEED = 12345


def reference_tensor_embedding(
    in_tensor: rpj.FreeTensor,
    gen_map: Sequence[int],
    out_width: int,
):
    """
    Test reference: naive forward implementation word-by-word tensor embedding.

    A tensor embedding maps the degree-one basis elements (generators) to a new
    basis and applies that mapping to every letter of every tensor word.

    For each basis word, the generator map is applied independently to every
    letter. If every letter is mapped, the coefficient is copied unchanged to
    the corresponding output word. If any letter is unmapped, the word is sent
    to zero. The degree-zero coefficient is preserved.

    Words are stored in flat degree blocks. ``word_offset`` converts a word to
    its offset within that block; ``degree_begin`` gives the start of the block
    in the full tensor.

    Deliberately straightforward unbatched version so each step is visible. Used
    to check the real implementation in ``roughpy_jax.generator_maps``.
    """

    def word_offset(word, width):
        """Flatten a word to its offset within one homogeneous degree."""
        offset = 0
        for letter in word:
            # Treat the word as a base-`width` number. For example, at
            # width 2 the word (1, 0, 1) has offset 1*2^2 + 0*2 + 1 = 5.
            offset = offset * width + letter
        return offset

    gen_map = np.asarray(gen_map)

    # A generator either maps to one output generator or is dropped.
    # Ignore UNMAPPED when checking injectivity: several input generators
    # may legitimately be dropped.
    mapped = gen_map[gen_map != UNMAPPED]
    if np.unique(mapped).size != mapped.size:
        raise ValueError("Generator map must be injective")

    # Every mapped generator must name a generator in the output basis.
    if np.any(mapped < 0) or np.any(mapped >= out_width):
        raise ValueError(
            f"Generator map entries must be {UNMAPPED} or in [0, {out_width})"
        )

    in_basis = in_tensor.basis

    # There must be one map entry for each input generator.
    if gen_map.ndim != 1 or gen_map.size != in_basis.width:
        raise ValueError("Generator map length must equal the input basis width")

    out_basis = rpj.TensorBasis(out_width, in_basis.depth)
    out_data = np.zeros(out_basis.size(), dtype=in_tensor.data.dtype)

    # Degree zero is the scalar/unit. A generator map does not affect it.
    out_data[0] = in_tensor.data[0]

    # Lift the generator map to words, degree by degree. A word is one
    # basis element: e.g. (1, 0) denotes e_1 e_0. Applying the lift means
    # applying gen_map independently to every letter in that word.
    for degree in range(1, in_basis.depth + 1):
        # degree_begin gets us to the start of the homogeneous degree.
        # word_offset below then locates a particular word within it.
        in_begin = in_basis.degree_begin[degree]
        out_begin = out_basis.degree_begin[degree]

        for word in product(range(in_basis.width), repeat=degree):
            mapped_word = tuple(gen_map[i] for i in word)

            # A word containing an unmapped generator is dropped entirely.
            if UNMAPPED in mapped_word:
                continue

            # Convert the multidimensional word indices to offsets in their
            # respective flat degree blocks.
            in_offset = word_offset(word, in_basis.width)
            out_offset = word_offset(mapped_word, out_basis.width)

            out_data[out_begin + out_offset] = in_tensor.data[in_begin + in_offset]

    return rpj.FreeTensor(out_data, out_basis)


def labelled_tensor(width, depth):
    """
    Tensor whose coefficients are their flat index + 10.

    Every value is non-zero (a 0 would look like a dropped word) and is
    visibly a value rather than an index. Used where expected arrays are
    written out by hand.
    """
    basis = rpj.TensorBasis(width, depth)
    return rpj.FreeTensor(np.arange(basis.size(), dtype=np.float32) + 10, basis)


def random_tensor(width, depth, seed):
    """Tensor with seeded random coefficients, for when values don't matter."""
    basis = rpj.TensorBasis(width, depth)
    data = np.random.default_rng(seed).standard_normal(basis.size())
    return rpj.FreeTensor(data.astype(np.float32), basis)


@pytest.fixture(
    params=[
        reference_tensor_embedding,
        tensor_embedding,
    ],
    ids=lambda f: f.__name__,
)
def embed_impl(request):
    """Each implementation under test, so contract tests run against all."""
    return request.param


def test_known_example_2_to_3(embed_impl):
    # gen_map: e0 -> e2, e1 -> e0. Output generator e1 is never hit.
    in_tensor = labelled_tensor(2, 3)

    result = embed_impl(in_tensor, gen_map=[2, 0], out_width=3)

    # Input coefficients by word:
    #   1: 10
    #   e0 e1: 11 12
    #   e00 e01 e10 e11: 13..16
    #   e000 .. e111: 17..24
    # Each expected block below lists the output words of that degree in
    # order, e.g. e0e1 (14) -> e2e0 sits at offset 2*3 + 0 = 6 of degree 2.
    # fmt: off
    degree_0 = [10]
    degree_1 = [12, 0, 11]
    degree_2 = [16, 0, 15, 0, 0, 0, 14, 0, 13]
    degree_3 = [
        24, 0, 23, 0, 0, 0, 22, 0, 21,  # e0..
        0, 0, 0, 0, 0, 0, 0, 0, 0,      # e1..
        20, 0, 19, 0, 0, 0, 18, 0, 17,  # e2..
    ]
    # fmt: on
    expected = np.array(degree_0 + degree_1 + degree_2 + degree_3, dtype=np.float32)

    assert result.basis.width == 3
    assert result.basis.depth == 3
    np.testing.assert_array_equal(result.data, expected)


def test_identity_map_is_unchanged(embed_impl):
    in_tensor = random_tensor(3, 3, seed=SEED)

    result = embed_impl(in_tensor, gen_map=[0, 1, 2], out_width=3)

    assert result.basis.width == 3
    assert result.basis.depth == 3
    np.testing.assert_array_equal(result.data, in_tensor.data)


def test_partial_map_3_to_2(embed_impl):
    # gen_map: e0 -> e1, e1 dropped, e2 -> e0. Output is narrower than input,
    # so this guards against assuming out_width >= in_width.
    in_tensor = labelled_tensor(3, 2)

    result = embed_impl(in_tensor, gen_map=[1, UNMAPPED, 0], out_width=2)

    # Input coefficients by word:
    #   1: 10
    #   e0 e1 e2: 11 12 13
    #   e00 e01 e02 e10 e11 e12 e20 e21 e22: 14..22
    # Words containing e1 vanish. The rest map letter by letter:
    #   e00 <- e22, e01 <- e20, e10 <- e02, e11 <- e00.
    degree_0 = [10]
    degree_1 = [13, 11]
    degree_2 = [22, 20, 16, 14]
    expected = np.array(degree_0 + degree_1 + degree_2, dtype=np.float32)

    assert result.basis.width == 2
    assert result.basis.depth == 2
    np.testing.assert_array_equal(result.data, expected)


def test_empty_domain_keeps_only_degree_zero(embed_impl):
    in_tensor = random_tensor(2, 2, seed=SEED)

    result = embed_impl(in_tensor, gen_map=[UNMAPPED, UNMAPPED], out_width=3)

    expected = np.zeros(rpj.TensorBasis(3, 2).size(), dtype=np.float32)
    expected[0] = in_tensor.data[0]

    assert result.basis.width == 3
    assert result.basis.depth == 2
    np.testing.assert_array_equal(result.data, expected)


@pytest.mark.parametrize(
    "gen_map, out_width",
    [
        ([2, 0], 3),  # both inputs mapped to one of three (0->2, 1->0)
        ([1, UNMAPPED, 0], 2),  # partial map
    ],
)
def test_embedding_is_algebra_homomorphism(embed_impl, gen_map, out_width):
    # u(x y) == u(x) u(y). This checks an algebraic property rather than
    # individual coefficients, so it is independent of the indexing logic.
    in_width = len(gen_map)
    depth = 3
    x = random_tensor(in_width, depth, seed=SEED)
    y = random_tensor(in_width, depth, seed=SEED + 1)  # differ from x

    def u(t):
        return embed_impl(t, gen_map=gen_map, out_width=out_width)

    lhs = u(rpj.ft_mul(x, y))
    rhs = rpj.ft_mul(u(x), u(y))

    np.testing.assert_allclose(lhs.data, rhs.data, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "gen_map, out_width",
    [
        ([0, 1], 2),  # identity map
        ([2, 0], 3),  # both inputs mapped to one of three (0->2, 1->0)
        ([1, UNMAPPED, 0], 2),  # partial map
    ],
)
def test_embedding_preserves_lie_brackets(embed_impl, gen_map, out_width):
    # u([x, y]) == [u(x), u(y)] where [x, y] = xy - yx is the commutator.
    # This follows from linearity and the homomorphism property, but is checked
    # directly because preserving the Lie bracket ensures the embedding also
    # respects the free Lie algebra structure.
    in_width = len(gen_map)
    depth = 3
    x = random_tensor(in_width, depth, seed=SEED)
    y = random_tensor(in_width, depth, seed=SEED + 1)  # differ from x

    def u(t):
        return embed_impl(t, gen_map=gen_map, out_width=out_width)

    def bracket(a, b):
        # The Lie bracket is the commutator [a, b] = ab - ba.
        data = rpj.ft_mul(a, b).data - rpj.ft_mul(b, a).data
        return rpj.FreeTensor(data, a.basis)

    lhs = u(bracket(x, y))
    rhs = bracket(u(x), u(y))

    np.testing.assert_allclose(lhs.data, rhs.data, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "gen_map, out_width",
    [
        ([2, 0], 3),  # full map into a wider space
        ([1, UNMAPPED, 0], 2),  # partial map, one coordinate dropped
    ],
)
def test_embedding_commutes_with_signature(embed_impl, gen_map, out_width):
    # S(i X) == i_*(S(X)): mapping a path's coordinates and then taking its
    # signature equals taking the signature and then embedding it. Coordinate
    # j of X becomes coordinate gen_map[j]; unmapped coordinates are dropped.
    in_width = len(gen_map)
    depth = 3
    n_pieces = 4
    increments = (
        np.random.default_rng(SEED)
        .standard_normal((n_pieces, in_width))
        .astype(np.float32)
    )

    # Directly embed the path itself by mapping its coordinates - corresponding
    # to the degree-one generators - rather than using tensor_embedding which
    # operates on the resulting signature. This keeps the two sides of
    # S(i X) == i_*(S(X)) distinct: the LHS embeds the path before taking its
    # signature; the RHS embeds the signature itself.
    mapped_increments = np.zeros((len(increments), out_width), dtype=np.float32)
    for j, target in enumerate(gen_map):
        if target != UNMAPPED:
            mapped_increments[:, target] = increments[:, j]

    def path_signature(incs):
        # Each straight segment is one abelian piece of a stream over [k, k+1).
        width = incs.shape[1]
        lie_basis = rpj.LieBasis(width, depth)
        data = np.zeros((n_pieces, lie_basis.size()), dtype=np.float32)

        # Each piece is a straight-line path increment, so it has no higher-degree
        # Lie information: e.g. [a, b, 0, 0, 0], rather than [a, b, c, d, e].
        # Put the increment into its degree-one Lie coordinates, leaving the rest zero.
        data[:, :width] = incs

        # Give each increment its own unit interval [k, k+1), then construct the
        # piecewise-abelian stream and take its signature over the full partition.
        partition = Partition(
            [float(k) for k in range(n_pieces + 1)], IntervalType.ClOpen
        )
        stream = rpj.piecewise_abelian_stream_from_data(
            rpj.Lie(data, lie_basis), partition
        )
        return rpj.signature(
            stream, RealInterval(0.0, float(n_pieces), IntervalType.ClOpen)
        )

    lhs = path_signature(mapped_increments)
    rhs = embed_impl(path_signature(increments), gen_map=gen_map, out_width=out_width)

    np.testing.assert_allclose(lhs.data, rhs.data, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "u_map, mid_width, v_map, out_width",
    [
        ([2, 0], 3, [1, UNMAPPED, 0], 2),  # composite [0, 1]
        ([1, UNMAPPED, 0], 2, [2, UNMAPPED], 3),  # composite [U, U, 2]
    ],
)
def test_embedding_respects_composition(embed_impl, u_map, mid_width, v_map, out_width):
    # Lifting u then v equals lifting the composite map v . u. A generator
    # dropped by u, or sent by u to one that v drops, is dropped by v . u.
    composite = [UNMAPPED if j == UNMAPPED else v_map[j] for j in u_map]
    x = random_tensor(len(u_map), 3, seed=SEED)

    two_steps = embed_impl(
        embed_impl(x, gen_map=u_map, out_width=mid_width),
        gen_map=v_map,
        out_width=out_width,
    )
    one_step = embed_impl(x, gen_map=composite, out_width=out_width)

    np.testing.assert_array_equal(two_steps.data, one_step.data)


@pytest.mark.parametrize(
    "width, n, m",
    [
        (2, 0, 3),  # zero shift first
        (2, 3, 0),  # zero shift second
        (3, 1, 2),
        (1, 2, 2),
    ],
)
def test_shifted_embeddings_compose(embed_impl, width, n, m):
    # A shifted embedding i_N places an algebra into a contiguous block of a
    # larger algebra by sending generator j to j + N. These embeddings are useful
    # for combining computations that use separate blocks of generators.
    #
    # Shifts compose additively: placing an algebra after N generators and then
    # shifting the result by M must be equivalent to placing it after N + M
    # generators directly:
    #
    #     i_M(i_N(j)) = (j + N) + M = i_{N+M}(j)
    #
    # This test asserts the lifted tensor embeddings preserve this composition law.
    def shift_embed(t, by):
        in_width = t.basis.width
        gen_map = [j + by for j in range(in_width)]
        return embed_impl(t, gen_map=gen_map, out_width=in_width + by)

    x = random_tensor(width, 3, seed=SEED)

    two_steps = shift_embed(shift_embed(x, n), m)
    one_step = shift_embed(x, n + m)

    np.testing.assert_array_equal(two_steps.data, one_step.data)


@pytest.mark.parametrize(
    "gen_map, out_width",
    [
        pytest.param([0, 0], 2, id="not-injective"),
        pytest.param([0, 2], 2, id="above-out-width"),
        pytest.param([0, -2], 2, id="negative-not-unmapped"),
        pytest.param([0], 2, id="too-short"),
        pytest.param([0, 1, UNMAPPED], 3, id="too-long"),
    ],
)
def test_invalid_gen_map_raises(embed_impl, gen_map, out_width):
    # All on a width-2 input. Several UNMAPPED entries are valid, which the
    # empty-domain test covers.
    in_tensor = random_tensor(2, 2, seed=SEED)

    with pytest.raises(ValueError):
        embed_impl(in_tensor, gen_map=gen_map, out_width=out_width)


def test_validate_gen_map():
    from roughpy_jax.generator_maps import _validate_gen_map

    # Empty map is valid for empty input width
    _validate_gen_map([], 0, 0)

    # Total identity maps
    _validate_gen_map([0], 1, 1)
    _validate_gen_map([0, 1], 2, 2)

    # Total permutation: mapping need not preserve generator order
    _validate_gen_map([1, 0], 2, 2)

    # Total injection into a wider output
    _validate_gen_map([2, 0], 2, 3)

    # Partial injection into a narrower output
    _validate_gen_map([0, 1, UNMAPPED], 3, 2)

    # Empty mapped domain: UNMAPPED is valid
    _validate_gen_map([UNMAPPED], 1, 1)
    _validate_gen_map([UNMAPPED], 1, 2)

    # Repeated UNMAPPED values do not violate injectivity
    _validate_gen_map([UNMAPPED, UNMAPPED], 2, 1)

    # Invalid input shape
    with pytest.raises(ValueError):
        _validate_gen_map([[0, 1]], 1, 2)

    # Negative input width
    with pytest.raises(ValueError):
        _validate_gen_map([0, 1], -1, 2)

    # Input too short
    with pytest.raises(ValueError):
        _validate_gen_map([0], 2, 2)

    # Input too long
    with pytest.raises(ValueError):
        _validate_gen_map([0, 1, UNMAPPED], 2, 3)

    # Negative not UNMAPPED
    with pytest.raises(ValueError):
        _validate_gen_map([0, -2], 2, 2)

    # Mapped generator outside output range
    with pytest.raises(ValueError):
        _validate_gen_map([0, 2], 2, 2)

    # Non-injective total map
    with pytest.raises(ValueError):
        _validate_gen_map([0, 0], 2, 2)

    # Non-injective partial map
    with pytest.raises(ValueError):
        _validate_gen_map([0, 1, 0], 3, 2)

    # Non-integer entries, including a mix of int and float
    with pytest.raises(TypeError):
        _validate_gen_map([0.0, 1.0], 2, 2)
    with pytest.raises(TypeError):
        _validate_gen_map([0, 1.0], 2, 2)

    # Booleans are not integer generators
    with pytest.raises(TypeError):
        _validate_gen_map([True, False], 2, 2)


@pytest.mark.parametrize(
    "gen_map, out_width, expected",
    [
        # Outputs 0, 2 come from inputs 1, 0 and output 1 has no source
        ([2, 0], 3, [1, UNMAPPED, 0]),
        # Partial map: unmapped input generators not in inverse
        ([1, UNMAPPED, 0], 2, [2, 0]),
        # Empty image: no output generator have sources
        ([UNMAPPED, UNMAPPED], 3, [UNMAPPED, UNMAPPED, UNMAPPED]),
    ],
)
def test_invert_gen_map(gen_map, out_width, expected):
    from roughpy_jax.generator_maps import _invert_gen_map

    inv_gen_map = _invert_gen_map(np.asarray(gen_map), out_width)
    np.testing.assert_array_equal(inv_gen_map, expected)


@st.composite
def embedding_cases(draw):
    """
    Small valid ``(tensor, gen_map, out_width)`` cases, partial maps included.
    """
    in_width = draw(st.integers(1, 4))
    out_width = draw(st.integers(1, 4))
    depth = draw(st.integers(0, 3))

    # Shuffle a pool containing each output generator once, plus enough UNMAPPED
    # entries to leave every input generator unmapped. Taking the first in_width
    # entries gives an injective map with any number of unmapped generators.
    pool = list(range(out_width)) + [UNMAPPED] * in_width
    gen_map = draw(st.permutations(pool))[:in_width]

    # Embedding only reindexes coefficients, so subnormal floating-point behaviour
    # is outside the property being tested here.
    basis = rpj.TensorBasis(in_width, depth)
    elements = st.floats(-100, 100, width=32, allow_subnormal=False)
    data = draw(arrays(np.float32, basis.size(), elements=elements))

    return rpj.FreeTensor(data, basis), gen_map, out_width


@pytest.mark.extra
@settings(deadline=None)  # Don't time out; reference impl can be slow.
@given(case=embedding_cases())
def test_production_matches_reference(case):
    in_tensor, gen_map, out_width = case

    expected = reference_tensor_embedding(in_tensor, gen_map, out_width)

    # gen_map passed as tuple to be a hashable for static JAX argument
    jitted_embedding = jax.jit(
        tensor_embedding,
        static_argnames=("gen_map", "out_width"),
    )
    actual = jitted_embedding(in_tensor, tuple(gen_map), out_width)

    # The embedding only copies coefficients, so results match exactly.
    np.testing.assert_array_equal(actual.data, expected.data)


# ---------------------------------------------------------------------------
# Production-only: batching and JAX transformations
# ---------------------------------------------------------------------------


def test_batched_matches_each_element(rpj_batch):
    # Check production embedding matches reference when working with batched tensors.
    gen_map, out_width = [1, UNMAPPED, 0], 2
    basis = rpj.TensorBasis(3, 2)
    batched = rpj.FreeTensor(
        rpj_batch.rng_uniform(-1.0, 1.0, basis.size(), np.float32), basis
    )

    result = tensor_embedding(batched, gen_map, out_width)
    assert result.data.shape == (*rpj_batch.shape, rpj.TensorBasis(out_width, 2).size())

    for idx in np.ndindex(rpj_batch.shape):
        single = rpj.FreeTensor(batched.data[idx], basis)
        expected = reference_tensor_embedding(single, gen_map, out_width)
        np.testing.assert_array_equal(result.data[idx], expected.data)


def test_jit_matches_eager():
    gen_map, out_width = (2, UNMAPPED, 0), 3
    x = random_tensor(3, 3, seed=SEED)

    jitted_embedding = jax.jit(
        tensor_embedding,
        static_argnames=("gen_map", "out_width"),
    )

    eager = tensor_embedding(x, gen_map, out_width)
    jitted = jitted_embedding(x, gen_map, out_width)
    np.testing.assert_array_equal(jitted.data, eager.data)


def test_vjp_is_transpose():
    # The embedding is linear, x -> M x, so its VJP is c -> M^T c. Build M column
    # by column from the reference (column k is the image of unit vector e_k).
    # Words dropped by an unmapped generator have a zero column, so get 0.
    gen_map, out_width = [1, UNMAPPED, 0], 2
    x = random_tensor(3, 2, seed=SEED)
    cotangent = random_tensor(out_width, 2, seed=SEED + 1).data

    def embed_data(data):
        return tensor_embedding(rpj.FreeTensor(data, x.basis), gen_map, out_width).data

    _, vjp = jax.vjp(embed_data, x.data)
    (actual,) = vjp(cotangent)

    # Construct the reference embedding matrix M. Applying a linear map to input
    # basis vector e_k gives column k of its matrix, so embed each unit vector and
    # stack the resulting output vectors as columns.
    unit_vectors = np.eye(x.basis.size(), dtype=np.float32)
    matrix = np.stack(
        [
            reference_tensor_embedding(
                rpj.FreeTensor(e, x.basis), gen_map, out_width
            ).data
            for e in unit_vectors
        ],
        axis=1,
    )
    np.testing.assert_array_equal(actual, matrix.T @ cotangent)
