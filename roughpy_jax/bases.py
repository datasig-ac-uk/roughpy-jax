"""Basis protocols, concrete basis types, and compatibility utilities."""

import typing
from collections.abc import Iterable
from typing import Literal, TypeVar, cast

import jax
import numpy as np
import numpy.typing as npt
from roughpy import compute as rpc

DegreeBeginArray = npt.NDArray[np.intp]

_BASIS_MAX_SIZE: int = (1 << 29) - 1
_BASIS_MAX_WIDTH: int = 255
_BASIS_MAX_DEPTH: int = 30


@typing.runtime_checkable
class Basis(typing.Protocol):
    """Structural protocol shared by basis objects used in ``roughpy_jax``.

    Any object implementing this protocol provides the width, truncation depth,
    and degree offsets needed to construct compatible tensor or Lie bases.
    """

    @property
    def width(self) -> int:
        """Return the number of letters generating the algebra."""
        ...

    @property
    def depth(self) -> int:
        """Return the maximum homogeneous degree represented by the basis."""
        ...

    @property
    def degree_begin(self) -> DegreeBeginArray:
        """Return the coordinate offset at which each degree begins."""
        ...

    def size(self) -> int:
        """Return the number of coordinates in the basis."""
        ...

    def __hash__(self) -> int:
        """Return a hash derived from the basis definition."""
        ...

    def __eq__(self, other: object) -> bool:
        """Compare two basis definitions for equality.

        :param other: Object to compare with this basis.
        :return: Whether ``other`` represents the same basis.
        """
        ...


BasisT = TypeVar("BasisT", bound=Basis)


def _basis_tree_flatten(basis):
    return (), basis


def _basis_tree_unflatten(aux_data, _children):
    return aux_data


def _tensor_alg_dim(width: int, depth: int) -> int:
    return (width ** (depth + 1) - 1) // (width - 1)


def _check_basis_configuration(width: int, depth: int):
    width = int(width)
    depth = int(depth)
    if width < 1 or width > _BASIS_MAX_WIDTH:
        raise ValueError(
            f"width {width} lies outside the supported range [0, {_BASIS_MAX_WIDTH})"
        )

    if depth < 0:
        raise ValueError("depth must be positive")

    if depth > _BASIS_MAX_DEPTH:
        raise ValueError(
            f"depth {depth} is not supported, the maximum supported depth is {_BASIS_MAX_DEPTH}"
        )

    if width > 1 and _tensor_alg_dim(width, depth) >= _BASIS_MAX_SIZE:
        raise ValueError(
            f"width {width} and depth {depth} exceeds the maximum dimension"
            f" for the tensor algebra."
        )


class TensorBasis(rpc.TensorBasis):
    """Represent the word basis of the tensor and shuffle algebras.

    Basis elements are indexed by words in the alphabet of ``width`` letters,
    truncated at words of length ``depth``.

    The total number of coordinates from degree zero through ``depth`` must
    be strictly less than ``2**29 - 1``. This count includes the empty word,
    so the maximum supported depth can be lower than 30 depending on the width.

    :param width: Number of letters in the generating alphabet, from 1 to 255 inclusive.
    :param depth: Maximum word length, from 0 to 30 inclusive, subject to the
        dimension limit.
    :raises ValueError: If the width, depth, or tensor dimension is outside the
        supported range.
    """

    def __init__(self, width: int, depth: int, *args, **kwargs):
        _check_basis_configuration(width, depth)
        super().__init__(width, depth, *args, **kwargs)


jax.tree_util.register_pytree_node(
    TensorBasis, _basis_tree_flatten, _basis_tree_unflatten
)


class LieBasis(rpc.LieBasis):
    """Represent a Hall basis of the free Lie algebra.

    A Hall basis is indexed by integer keys k > 0. To each key there is an
    associated pair of parents (a, b) where a and b are both keys belonging
    to the Hall basis. The exceptions are the "letters", which are those keys
    k for which the parents are (0, k). For convenience, we usually add a null
    element to the basis at key 0 and with parents (0, 0), which serves to
    offset elements correctly. However, this is not a valid key for the vectors
    and thus the key to index map subtracts 1 from the key to obtain the
    position in the vector.

    The default constructor requires only width and depth and constructs a
    Hall set greedily, minimizing the degree of the left parent. For instance,
    for width 2 and depth 4, the basis contains 5 keys 1 -> (0, 1), 2 -> (0, 2),
    3 -> (1, 2) (which represents the bracket [1,2]), 4 -> (1, 3) ([1,[1,2]]),
    and 5 -> (2, 3) ([2,[1,2]]).

    This implementation is designed to be flexible as to the exact contents of
    the Hall set, provided it is given in the format described above. The basis
    must also be ordered by degree, so elements of degree k must appear
    sequentially and between elements of degree k - 1 and degree k + 1 (if such
    elements exist).

    The corresponding tensor basis at the same width and depth must have
    strictly fewer than ``2**29 - 1`` coordinates, counting all degrees from
    zero through ``depth``. This can lower the maximum supported depth below 30.

    :param width: Number of letters generating the free Lie algebra, from 1 to
        255 inclusive.
    :param depth: Maximum bracket degree, from 0 to 30 inclusive, subject to the
        tensor dimension limit.
    :raises ValueError: If the width, depth, or corresponding tensor dimension
        is outside the supported range.
    """

    def __init__(self, width: int, depth: int, *args, **kwargs):
        _check_basis_configuration(width, depth)
        super().__init__(width, depth, *args, **kwargs)


jax.tree_util.register_pytree_node(LieBasis, _basis_tree_flatten, _basis_tree_unflatten)


def check_basis_compat(
    first_basis: Basis,
    *other_bases: Basis,
    exact: bool = False,
    same_type: bool = False,
) -> None:
    """Check that a collection of basis objects is compatible.

    Width equality is always required. Setting ``exact`` additionally requires
    equal depths, while ``same_type`` requires the same concrete basis type.
    The two optional checks may be enabled independently or together.

    :param first_basis: Reference basis used for compatibility checks.
    :param other_bases: Additional basis objects to validate against ``first_basis``.
    :param exact: Whether to require equal depths as well as equal widths.
    :param same_type: Whether to require identical concrete basis types.
    :raises ValueError: If any requested compatibility condition fails.
    """
    for i, basis in enumerate(other_bases):
        if (
            basis.width != first_basis.width
            or (exact and basis.depth != first_basis.depth)
            or (same_type and type(basis) is not type(first_basis))
        ):
            raise ValueError(f"Incompatible width between basis 0 and basis {i + 1}")


def result_basis(
    *bases: BasisT | Iterable[BasisT],
    strategy: Literal["first", "max_depth", "min_depth"] = "max_depth",
) -> BasisT:
    """Select a result basis from a compatible collection of same-type bases.

    This helper first checks that all supplied bases are compatible and of the
    same concrete basis type, then selects one of them using a built-in
    strategy. The available strategies are ``"first"``, ``"max_depth"``, and
    ``"min_depth"``.

    The candidate bases may be supplied either as positional arguments or as a
    single iterable of bases.

    :param bases: Candidate bases supplied positionally or as one iterable.
    :param strategy: Selection strategy used to choose the result basis.
    :return: The selected basis.
    :raises ValueError: If no bases are supplied, if the bases are incompatible,
        or if an unknown strategy is requested.
    """
    if (
        len(bases) == 1
        and isinstance(bases[0], Iterable)
        and not isinstance(bases[0], Basis)
    ):
        candidates = tuple(cast(Iterable[BasisT], bases[0]))
    else:
        candidates = cast(tuple[BasisT, ...], bases)

    if not candidates:
        raise ValueError("expected at least one basis")

    basis, *tail = candidates
    check_basis_compat(basis, *tail, same_type=True)

    if strategy == "first":
        return basis

    if strategy == "max_depth":
        return max(candidates, key=lambda item: item.depth)

    if strategy == "min_depth":
        return min(candidates, key=lambda item: item.depth)

    raise ValueError(f"unknown basis selection strategy: {strategy}")


def to_tensor_basis(basis: Basis) -> TensorBasis:
    """Construct the tensor basis corresponding to ``basis``.

    This helper accepts any basis-like object and returns the word basis for
    the tensor algebra and shuffle algebra with matching width and depth. It is
    used to construct a consistent algebra environment.

    :param basis: Basis-like object providing ``width`` and ``depth``.
    :return: Tensor basis with the same width and depth as ``basis``.
    """
    return TensorBasis(basis.width, basis.depth)


def to_lie_basis(basis: Basis) -> LieBasis:
    """Construct the Lie basis corresponding to ``basis``.

    This helper accepts any basis-like object and returns the Lie basis with
    matching width and depth. It is used to construct a consistent algebra
    environment.

    :param basis: Basis-like object providing ``width`` and ``depth``.
    :return: Lie basis with the same width and depth as ``basis``.
    """
    return LieBasis(basis.width, basis.depth)
