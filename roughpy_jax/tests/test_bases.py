from dataclasses import dataclass

import jax
import numpy as np
import numpy.typing as npt
import pytest

from roughpy_jax import bases as rpj_bases


@dataclass(frozen=True)
class MockBasis:
    width: int
    depth: int
    degree_begin: npt.NDArray[np.intp]

    def size(self) -> int:
        return int(self.degree_begin[-1])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MockBasis):
            return False
        return (
            self.width == other.width
            and self.depth == other.depth
            and np.array_equal(self.degree_begin, other.degree_begin)
        )

    def __hash__(self) -> int:
        return hash((self.width, self.depth, tuple(self.degree_begin.tolist())))


def make_mock_basis(width: int, depth: int) -> MockBasis:
    return MockBasis(
        width,
        depth,
        np.array([0, 1, width + 1], dtype=np.intp),
    )


@pytest.mark.parametrize("basis_type", [rpj_bases.TensorBasis, rpj_bases.LieBasis])
@pytest.mark.parametrize(
    ("width", "depth"),
    [
        pytest.param(-1, 1, id="negative-width"),
        pytest.param(0, 1, id="zero-width"),
        pytest.param(256, 1, id="width-above-limit"),
        pytest.param(2, -1, id="negative-depth"),
        pytest.param(1, 31, id="depth-above-limit"),
        pytest.param(2, 28, id="tensor-dimension-at-limit"),
        pytest.param(255, 4, id="tensor-dimension-above-limit"),
        pytest.param(np.int64(8), 21, id="numpy-width"),
        pytest.param(8, np.int64(21), id="numpy-depth"),
    ],
)
def test_basis_constructor_rejects_out_of_spec_dimensions(
    basis_type, width, depth, monkeypatch
):
    def fail_native_init(*args, **kwargs):
        pytest.fail("Invalid dimensions reached the native basis constructor")

    # Several invalid configurations would generate very large Hall sets.
    monkeypatch.setattr(basis_type.__base__, "__init__", fail_native_init)

    with pytest.raises(ValueError):
        basis_type(width=width, depth=depth)


@pytest.mark.parametrize("basis_type", [rpj_bases.TensorBasis, rpj_bases.LieBasis])
@pytest.mark.parametrize(("width", "depth"), [(1, 0), (255, 1), (1, 30)])
def test_basis_constructor_accepts_inclusive_width_and_depth_limits(
    basis_type, width, depth
):
    basis = basis_type(width=width, depth=depth)

    assert basis.width == width
    assert basis.depth == depth


def test_tensor_basis_accepts_last_binary_depth_below_dimension_limit():
    basis = rpj_bases.TensorBasis(width=2, depth=27)

    assert basis.size() == 2**28 - 1


def test_check_basis_compat_accepts_same_width():
    tensor_basis = rpj_bases.TensorBasis(2, 3)
    lie_basis = rpj_bases.LieBasis(2, 5)
    mock_basis = make_mock_basis(2, 4)

    rpj_bases.check_basis_compat(tensor_basis, lie_basis, mock_basis)


def test_check_basis_compat_rejects_different_width():
    first = rpj_bases.TensorBasis(2, 3)
    second = rpj_bases.LieBasis(3, 3)

    with pytest.raises(ValueError, match="Incompatible width"):
        rpj_bases.check_basis_compat(first, second)


def test_check_basis_compat_exact_rejects_different_depth():
    first = rpj_bases.TensorBasis(2, 3)
    second = rpj_bases.TensorBasis(2, 4)

    with pytest.raises(ValueError, match="Incompatible width"):
        rpj_bases.check_basis_compat(first, second, exact=True)


def test_check_basis_compat_same_type_rejects_different_basis_type():
    tensor_basis = rpj_bases.TensorBasis(2, 3)
    lie_basis = rpj_bases.LieBasis(2, 3)

    with pytest.raises(ValueError, match="Incompatible width"):
        rpj_bases.check_basis_compat(tensor_basis, lie_basis, same_type=True)


def test_result_basis_uses_selection_strategy():
    shallow = rpj_bases.TensorBasis(2, 2)
    medium = rpj_bases.TensorBasis(2, 3)
    deep = rpj_bases.TensorBasis(2, 5)

    assert rpj_bases.result_basis(shallow, medium, deep, strategy="first") is shallow
    assert rpj_bases.result_basis(shallow, medium, deep, strategy="max_depth") is deep
    assert (
        rpj_bases.result_basis(shallow, medium, deep, strategy="min_depth") is shallow
    )


def test_result_basis_accepts_single_iterable():
    bases = [rpj_bases.LieBasis(2, 2), rpj_bases.LieBasis(2, 4)]

    assert rpj_bases.result_basis(bases).depth == 4


def test_result_basis_rejects_empty_input():
    with pytest.raises(ValueError, match="expected at least one basis"):
        rpj_bases.result_basis([])


def test_result_basis_rejects_unknown_strategy():
    basis = rpj_bases.TensorBasis(2, 3)

    with pytest.raises(ValueError, match="unknown basis selection strategy"):
        rpj_bases.result_basis(
            basis,
            strategy="largest",  # ty: ignore[invalid-argument-type]
        )


def test_to_tensor_basis_converts_basis_like_object():
    basis_like = make_mock_basis(3, 4)

    result = rpj_bases.to_tensor_basis(basis_like)

    assert isinstance(result, rpj_bases.TensorBasis)
    assert result.width == basis_like.width
    assert result.depth == basis_like.depth


def test_to_lie_basis_converts_basis_like_object():
    basis_like = make_mock_basis(4, 3)

    result = rpj_bases.to_lie_basis(basis_like)

    assert isinstance(result, rpj_bases.LieBasis)
    assert result.width == basis_like.width
    assert result.depth == basis_like.depth


def test_basis_protocol_matches_basis_like_object():
    basis_like = make_mock_basis(2, 2)

    assert isinstance(basis_like, rpj_bases.Basis)


def test_basis_like_object_is_hashable_and_comparable():
    basis_like = make_mock_basis(2, 3)
    same_basis = make_mock_basis(2, 3)
    different_basis = make_mock_basis(2, 4)

    assert basis_like == same_basis
    assert basis_like != different_basis
    assert hash(basis_like) == hash(same_basis)


@pytest.mark.parametrize("basis_type", [rpj_bases.TensorBasis, rpj_bases.LieBasis])
def test_concrete_basis_is_hashable_and_comparable(basis_type):
    basis = basis_type(3, 4)
    same_basis = basis_type(3, 4)
    different_basis = basis_type(3, 5)

    assert basis == same_basis
    assert basis != different_basis
    assert hash(basis) == hash(same_basis)


@pytest.mark.parametrize(
    ("basis_type", "width", "depth"),
    [
        (rpj_bases.TensorBasis, 3, 4),
        (rpj_bases.LieBasis, 2, 5),
    ],
)
def test_basis_pytree_flatten_has_no_dynamic_leaves(basis_type, width, depth):
    basis = basis_type(width, depth)

    leaves, treedef = jax.tree_util.tree_flatten(basis)

    assert leaves == []
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, basis_type)
    assert rebuilt == basis


@pytest.mark.parametrize(
    ("basis_type", "width", "depth"),
    [
        (rpj_bases.TensorBasis, 4, 3),
        (rpj_bases.LieBasis, 3, 4),
    ],
)
def test_basis_pytree_unflatten_preserves_static_basis_data(basis_type, width, depth):
    basis = basis_type(width, depth)

    leaves, aux_data = rpj_bases._basis_tree_flatten(basis)

    assert leaves == ()

    rebuilt = rpj_bases._basis_tree_unflatten(aux_data, leaves)

    assert isinstance(rebuilt, basis_type)
    assert rebuilt is basis
    assert rebuilt.width == basis.width
    assert rebuilt.depth == basis.depth
    np.testing.assert_array_equal(rebuilt.degree_begin, basis.degree_begin)
