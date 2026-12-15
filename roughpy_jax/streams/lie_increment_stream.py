"""Provide streams backed by cached dyadic Lie increments."""

import dataclasses
import inspect
import math
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any, Self, TypeAlias, TypeVar, cast

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from roughpy_jax.algebra import (
    FreeTensor,
    Lie,
    LieBasis,
    TensorBasis,
    ft_exp,
    ft_fmexp,
    lie_to_tensor,
    to_log_signature,
)
from roughpy_jax.bases import to_tensor_basis
from roughpy_jax.intervals import (
    DyadicInterval,
    Interval,
    IntervalType,
    RealInterval,
)

from .concepts import Stream
from .utils import _index_stream_batch

T = TypeVar("T", bound="LieIncrementStream")


def _zero_lie(basis: LieBasis, batch_dims: tuple[int, ...], dtype: jnp.dtype) -> Lie:
    data = jnp.zeros((*batch_dims, basis.size()), dtype=dtype)
    return Lie(data, basis)


LeftT = TypeVar("LeftT")
RightT = TypeVar("RightT")
AccT = TypeVar("AccT")

DQInitT: TypeAlias = Callable[..., AccT]
DQLeftGetterT: TypeAlias = Callable[..., LeftT]
DQRightGetterT: TypeAlias = Callable[..., RightT]
DQCombineT: TypeAlias = Callable[..., AccT]


def _resolve_short_case(
    inf_trim: int,
    sup_trim: int,
    inf_scaled: float,
    sup_scaled: float,
    is_clopen: bool,
) -> tuple[int, int]:
    if sup_trim < inf_trim:
        return inf_trim, inf_trim

    if is_clopen:
        k1 = inf_trim
        k2 = k1 + (0 if sup_trim == sup_scaled else 1)
        return k1, k2

    k2 = sup_trim
    k1 = k2 - (0 if inf_trim == inf_scaled else 1)

    return k1, k2


def _tree_where(mask: jax.Array, candidate, current):
    """Select query-batched pytree leaves while preserving their trailing axes."""

    def select(candidate_leaf, current_leaf):
        mask_shape = mask.shape + (1,) * (candidate_leaf.ndim - mask.ndim)
        return jnp.where(mask.reshape(mask_shape), candidate_leaf, current_leaf)

    return jax.tree.map(select, candidate, current)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["cache"],
    meta_fields=["cache_basis", "query_basis", "group_basis"],
)
@dataclasses.dataclass(frozen=True)
class _QueryContext:
    cache: jax.Array
    cache_basis: LieBasis
    query_basis: LieBasis
    group_basis: TensorBasis


def _is_clopen(itype: IntervalType) -> bool:
    return itype == IntervalType.ClOpen


@partial(
    jax.jit,
    static_argnames=(
        "resolution",
        "query_interval_type",
        "cache_interval_type",
        "init",
        "get_left",
        "get_right",
        "combine",
    ),
)
def _query_dyadic_cache(
    infs: jax.Array,
    sups: jax.Array,
    context: Any,
    *,
    resolution: int,
    query_interval_type: IntervalType,
    cache_interval_type: IntervalType,
    init: Callable,
    get_left: Callable,
    get_right: Callable,
    combine: Callable,
):
    inf_scaled = jnp.ldexp(infs, resolution)
    sup_scaled = jnp.ldexp(sups, resolution)

    # When the query and cache use different endpoint conventions, move the
    # endpoint excluded by the query in by one finest-level interval if it is
    # exactly aligned. Unaligned endpoints already round inward.
    if not _is_clopen(query_interval_type) and _is_clopen(cache_interval_type):
        inf_is_aligned = inf_scaled == jnp.ceil(inf_scaled)
        inf_scaled = jnp.where(inf_is_aligned, inf_scaled + 1, inf_scaled)
    elif _is_clopen(query_interval_type) and not _is_clopen(cache_interval_type):
        sup_is_aligned = sup_scaled == jnp.floor(sup_scaled)
        sup_scaled = jnp.where(sup_is_aligned, sup_scaled - 1, sup_scaled)

    inf_integer = jnp.ceil(inf_scaled).astype(jnp.int32)
    sup_integer = jnp.ceil(sup_scaled).astype(jnp.int32)

    empty = (sups <= infs) | (sup_integer <= inf_integer)

    # Size the first dyadic from the rounded cell count, not the unrounded
    # length: rounding can add up to one cell, and init reads a single dyadic,
    # so a level chosen from the unrounded length can miss half the cells.
    num_cells = sup_integer - inf_integer
    scaled_length = jnp.ldexp(num_cells.astype(sup_scaled.dtype), -resolution)
    scaled_length = jnp.where(empty, jnp.ones_like(scaled_length), scaled_length)
    _, exponent = jnp.frexp(scaled_length)
    coarse_resolution = 1 - exponent

    # There's three cases to handle here:
    #   1) the interval is non-empty and longer than 2^{-R}
    #   2) query interval is effectively empty
    #   3) query interval is shorter than the dyadic intervals of resolution R.
    # Each case has to be handled carefully. In the normal case, we do an expansion
    # starting from the largest contained dyadic outwards with at most R+1 steps.
    # For the empty case, the result should be the zero Lie. For the short case,
    # we return the Lie of the contained end-point if it exists and zero otherwise.
    # All three cases are computed simulataneously (needed for parallelism) with
    # the init function getting the correct value for the short case.
    short = ~empty & (coarse_resolution > resolution)
    normal = ~empty & ~short
    steps = jnp.where(normal, resolution - coarse_resolution, 0)

    step_scale = jnp.left_shift(jnp.ones_like(steps), steps)
    inf_working = (inf_integer + step_scale - 1) >> steps
    sup_working = sup_integer >> steps

    normal_k_left = inf_working
    normal_k_right = jnp.where(
        sup_working < inf_working,
        inf_working,
        sup_working,
    )
    initial_k_left = jnp.where(normal, normal_k_left, inf_integer)
    initial_k_right = jnp.where(
        normal,
        normal_k_right,
        jnp.where(short, sup_integer, inf_integer),
    )
    initial_resolution = jnp.where(normal, coarse_resolution, resolution)

    accumulator = init(context, initial_k_left, initial_k_right, initial_resolution)

    inf_difference = (inf_working << steps) - inf_integer
    sup_difference = sup_integer - (sup_working << steps)

    def expand(state, iteration):
        inf_cur, sup_cur, acc_cur = state
        active = normal & (iteration <= steps)
        bit_position = jnp.where(active, steps - iteration, 0)
        res_cur = jnp.where(active, coarse_resolution + iteration, resolution)

        inf_bit = jnp.where(active, (inf_difference >> bit_position) & 1, 0)
        sup_bit = jnp.where(active, (sup_difference >> bit_position) & 1, 0)

        left_k = (inf_cur << 1) - inf_bit
        right_k = sup_cur << 1

        left = get_left(context, left_k, res_cur, inf_bit)
        right = get_right(context, right_k, res_cur, sup_bit)

        candidate = combine(context, left, acc_cur, right)
        acc_next = _tree_where(active, candidate, acc_cur)

        inf_next = jnp.where(active, left_k, inf_cur)
        sup_next = jnp.where(active, right_k + sup_bit, sup_cur)

        return (inf_next, sup_next, acc_next), None

    iterations = jnp.arange(1, resolution + 1, dtype=jnp.int32)
    (_, _, accumulator), _ = jax.lax.scan(
        expand, (inf_working, sup_working, accumulator), iterations
    )

    return accumulator


def _dyadic_tree_index(cache: jax.Array, k: jax.Array, n: jax.Array) -> jax.Array:
    level_start = cache.shape[0] - jnp.left_shift(1, n + 1)
    return level_start + k


def _dyadic_tree_get_lie(
    context: _QueryContext, k: jax.Array, n: jax.Array, digit: jax.Array
) -> Lie:
    active = digit != 0
    # The query construction keeps this index in bounds even when inactive;
    # mask the gathered value rather than routing the index through a sentinel.
    index = _dyadic_tree_index(context.cache, k, n)
    data = context.cache[index]
    mask_shape = active.shape + (1,) * (data.ndim - active.ndim)
    data = jnp.where(active.reshape(mask_shape), data, jnp.zeros_like(data))
    return Lie(data, context.cache_basis)


def _dyadic_query_init_lie(
    context: _QueryContext, k1: jax.Array, k2: jax.Array, n: jax.Array
) -> Lie:
    nonempty = k1 != k2
    # Empty queries still provide an in-bounds index, whose value is discarded.
    index = _dyadic_tree_index(context.cache, k1, n)
    data = context.cache[index]
    mask_shape = nonempty.shape + (1,) * (data.ndim - nonempty.ndim)
    data = jnp.where(nonempty.reshape(mask_shape), data, jnp.zeros_like(data))
    result = Lie(data, context.cache_basis)

    if context.query_basis is not context.cache_basis:
        result = result.change_depth(context.query_basis.depth)

    return result


def _tree_lie_combine(
    context: _QueryContext, left: Lie, accumulator: Lie, right: Lie
) -> Lie:
    tensor_basis = context.group_basis
    result = FreeTensor.identity(
        tensor_basis,
        dtype=accumulator.data.dtype,
        batch_dims=accumulator.data.shape[:-1],
    )
    result = ft_fmexp(result, lie_to_tensor(left), out_basis=tensor_basis)
    result = ft_fmexp(result, lie_to_tensor(accumulator), out_basis=tensor_basis)
    result = ft_fmexp(result, lie_to_tensor(right), out_basis=tensor_basis)
    return to_log_signature(result, context.query_basis)


def _dyadic_query_legacy(
    query: Interval,
    resolution: int,
    init: DQInitT,
    get_left: DQLeftGetterT,
    get_right: DQRightGetterT,
    combine: DQCombineT,
    cache_interval_type: IntervalType = IntervalType.ClOpen,
) -> AccT:
    is_clopen = cache_interval_type == IntervalType.ClOpen

    inf_scaled = math.ldexp(query.inf, resolution)
    sup_scaled = math.ldexp(query.sup, resolution)
    inf = math.ceil(inf_scaled)
    sup = math.floor(sup_scaled)

    # If query and cache interval types differ, nudge the endpoint that is
    # excluded by the query but included by the cache inward at dyadic points.
    if query.interval_type != cache_interval_type:
        if query.interval_type == IntervalType.OpenCl and is_clopen:
            if inf_scaled == inf:
                inf += 1
                inf_scaled = inf
        elif query.interval_type == IntervalType.ClOpen and not is_clopen:
            if sup_scaled == sup:
                sup -= 1
                sup_scaled = sup

    if sup < inf:
        return init(inf, inf, resolution)

    effective_width = math.ldexp(sup_scaled - inf_scaled, -resolution)
    _, exponent = math.frexp(effective_width)
    coarse_resolution = 1 - exponent

    # When the query interval is smaller than the shortest dyadics provided here then special care is needed
    # We have to determine if the included end of any max-resolution interval is contained in the query interval.
    # This should be the case if the rounded inf and sup are different, in which case it is just a matter of
    # selecting the one that lies inside the interval. Which endpoint this is depends on the direction of rounding.
    if coarse_resolution > resolution:
        k1, k2 = _resolve_short_case(inf, sup, inf_scaled, sup_scaled, is_clopen)
        return init(k1, k2, resolution)

    steps = resolution - coarse_resolution
    inf_working = (inf + ((1 << steps) - 1)) >> steps
    sup_working = sup >> steps

    if sup_working < inf_working:
        return init(inf_working, inf_working, coarse_resolution)

    result = init(inf_working, sup_working, coarse_resolution)

    for i in range(1, steps + 1):
        j = steps - i
        r = coarse_resolution + i

        inf_bit = (inf >> j) & 1
        sup_bit = (sup >> j) & 1

        # The update of working values needs to be handled with care. This depends on whether
        # the dyadic intervals are open on the right or left. In the first case (clopen) the
        # value passed as the first argument to get_right should be 2*sup_working and the
        # new bit should be added after this call. For get_left, the first argument should
        # be the fully updated 2*inf_working - inf_bit. In the second case, the reverse
        # holds: inf_working has a two-stage update and sup_working has a one-stage update.
        if is_clopen:
            left_k = (inf_working << 1) - inf_bit
            right_k = sup_working << 1
            left = get_left(left_k, r, inf_bit)
            right = get_right(right_k, r, sup_bit)
            inf_working = left_k
            sup_working = right_k + sup_bit
        else:
            left_k = inf_working << 1
            right_k = (sup_working << 1) + sup_bit
            left = get_left(left_k, r, inf_bit)
            right = get_right(right_k, r, sup_bit)
            inf_working = left_k - inf_bit
            sup_working = right_k

        result = combine(left, result, right)

    return result


def dyadic_query(
    query: Interval,
    resolution: int,
    init: DQInitT,
    get_left: DQLeftGetterT,
    get_right: DQRightGetterT,
    combine: DQCombineT,
    cache_interval_type: IntervalType = IntervalType.ClOpen,
    *,
    context: Any = None,
) -> AccT:
    """Query a dyadic cache over one or more intervals.

    Endpoint arrays define leading query batch dimensions. The callbacks receive
    arrays with that shape and must return JAX-compatible pytrees that preserve
    those dimensions. The current callback signatures are
    ``init(context, k1, k2, n)``, ``get_left(context, k, n, digit)``,
    ``get_right(context, k, n, digit)``, and
    ``combine(context, left, accumulator, right)``.

    The callback contract used before batched queries were supported is retained
    for source compatibility. Legacy callbacks omit ``context``, are selected
    when ``init`` has three parameters, and use the scalar Python implementation.

    :param query: Interval or batch of intervals to query.
    :param resolution: Finest dyadic resolution available in the cache.
    :param init: Callback that constructs the initial accumulator.
    :param get_left: Callback that retrieves an increment to prepend.
    :param get_right: Callback that retrieves an increment to append.
    :param combine: Callback that combines the left increment, accumulator, and
        right increment.
    :param cache_interval_type: Endpoint convention used by the cached dyadic
        intervals. Queries using the opposite convention are adjusted at aligned
        endpoints.
    :param context: Arbitrary callback context for the batched callback API.
    :return: The accumulator produced for each query interval.
    """
    # Keep the old callback API working for downstream users.  The new API is
    # deliberately dispatched to the same JIT kernel used by LieIncrementStream.
    if len(inspect.signature(init).parameters) == 3:
        return _dyadic_query_legacy(
            query,
            resolution,
            init,
            get_left,
            get_right,
            combine,
            cache_interval_type,
        )

    return _query_dyadic_cache(
        jnp.asarray(query.inf),
        jnp.asarray(query.sup),
        context,
        resolution=resolution,
        query_interval_type=query.interval_type,
        cache_interval_type=cache_interval_type,
        init=init,
        get_left=get_left,
        get_right=get_right,
        combine=combine,
    )


def _make_finest_increment_body(
    state, current, *, input_lie_basis, cache_lie_basis, tensor_basis
):
    current_bucket, current_acc, current_out = state
    bucket, data = current

    current_tensor = lie_to_tensor(Lie(data, input_lie_basis))

    def same_bucket():
        return ft_fmexp(
            current_acc, current_tensor, out_basis=tensor_basis
        ), current_out

    def next_bucket():
        next_acc = ft_exp(
            current_tensor.change_depth(tensor_basis.depth),
            out_basis=tensor_basis,
        )

        logsig = to_log_signature(current_acc, cache_lie_basis)
        next_out = current_out.at[current_bucket, ...].set(logsig.data)

        return next_acc, next_out

    acc, out = jax.lax.cond(bucket == current_bucket, same_bucket, next_bucket)

    return (bucket, acc, out), None


@partial(jax.jit, static_argnames=("resolution", "cache_lie_basis", "input_lie_basis"))
def _make_finest_increment_level(
    buckets: jax.Array,
    data: jax.Array,
    *,
    resolution: int,
    cache_lie_basis: LieBasis,
    input_lie_basis: LieBasis,
) -> jax.Array:
    """Construct a finest cache level from chronologically ordered increments."""
    num_buckets = 1 << resolution
    tensor_basis = to_tensor_basis(cache_lie_basis)

    _time_dim, *batch_dims, _ = data.shape

    offsets = jnp.searchsorted(
        buckets, jnp.arange(num_buckets + 1, dtype=buckets.dtype), side="left"
    )
    ends = offsets[1:]

    accumulator = FreeTensor.identity(
        tensor_basis, dtype=data.dtype, batch_dims=(num_buckets, *batch_dims)
    )

    def has_increments(state):
        return jnp.any(state[0] < ends)

    def accumulate(state):
        positions, accumulator = state
        active = positions < ends
        mask = active.reshape((num_buckets,) + (1,) * (len(batch_dims) + 1))
        increment = jnp.where(
            mask, data[jnp.minimum(positions, data.shape[0] - 1), ...], 0
        )
        exponent = lie_to_tensor(Lie(increment, input_lie_basis))
        accumulator = ft_fmexp(accumulator, exponent, out_basis=tensor_basis)
        return positions + active.astype(positions.dtype), accumulator

    _, accumulator = jax.lax.while_loop(
        has_increments, accumulate, (offsets[:-1], accumulator)
    )
    return to_log_signature(accumulator, cache_lie_basis).data


@partial(
    jax.jit,
    static_argnames=("resolution", "cache_lie_basis", "squeeze_leading_dimension"),
)
def _extend_from_finest_level(
    finest: jax.Array,
    *,
    resolution: int,
    cache_lie_basis: LieBasis,
    squeeze_leading_dimension: bool,
) -> jax.Array:
    # The stacking of input arrays in the wrapping function always introduces a new batching
    # dimension, which might be 1 if the input data was a single array. Perserving the batching
    # dimensions of the original data might involve a squeeze of the first batch dimension, if
    # a single input array was given, the flag tells us if it is necessary.
    if squeeze_leading_dimension and finest.shape[1] == 1:
        finest = jnp.squeeze(finest, axis=1)

    levels = [finest]

    for i in range(resolution):
        left = Lie(levels[i][0::2, ...], cache_lie_basis)
        right = Lie(levels[i][1::2, ...], cache_lie_basis)

        next_level = ft_exp(lie_to_tensor(left))
        next_level = ft_fmexp(next_level, lie_to_tensor(right))

        levels.append(to_log_signature(next_level, cache_lie_basis).data)

    zero = jnp.zeros((1, *finest.shape[1:]), dtype=finest.dtype)
    levels.append(zero)

    return jnp.concatenate(levels, axis=0)


def compute_separating_resolution(
    timestamps: list[jax.Array],
    min_ts: ArrayLike | None = None,
    max_ts: ArrayLike | None = None,
    sorted_arrays: bool = False,
) -> int:
    """Estimate a dyadic resolution that separates adjacent timestamps.

    The returned resolution is suitable as an initial choice for
    :meth:`LieIncrementStream.from_increments`. Callers may select a larger or
    smaller resolution according to the temporal scale at which the resulting
    stream will be queried.

    Repeated timestamps do not impose a separation requirement because their
    increments are combined in input order within one finest-level bucket. If
    ``sorted_arrays`` is false, each array is sorted before its positive adjacent
    differences are inspected. The smallest such difference is compared with the
    complete extent from ``min_ts`` to ``max_ts``. One additional level is used
    when the relative separation is exactly a power of two, since the stream
    support must extend strictly beyond its largest timestamp.

    This is a host-side shape-planning operation and is not intended for use
    inside :func:`jax.jit`: the returned integer determines the shape of the
    dyadic cache. Compute it before tracing and pass the selected resolution
    explicitly to :meth:`LieIncrementStream.from_increments`.

    :param timestamps: Nonempty one-dimensional timestamp arrays. Differences
        are considered within each array, not between separate arrays.
    :param min_ts: Optional precomputed lower extent across all timestamp arrays.
        If omitted, it is computed from ``timestamps``.
    :param max_ts: Optional precomputed upper extent across all timestamp arrays.
        If omitted, it is computed from ``timestamps``.
    :param sorted_arrays: If true, assume every timestamp array is already sorted.
    :return: A nonnegative candidate dyadic resolution, or zero when the arrays
        contain no distinct adjacent timestamp pairs.
    :raises ValueError: If no timestamp arrays are supplied or any array is empty.
    :raises ValueError: If ``max_ts`` is less than ``min_ts``.
    """
    if not timestamps:
        raise ValueError("timestamps must not be empty")

    if any(arr.size == 0 for arr in timestamps):
        raise ValueError("timestamp arrays must not be empty")

    if not sorted_arrays:
        timestamps = [jnp.sort(arr) for arr in timestamps]

    if min_ts is None:
        min_ts = min(jnp.min(arr) for arr in timestamps)

    if max_ts is None:
        max_ts = max(jnp.max(arr) for arr in timestamps)

    min_ts = jnp.asarray(min_ts)
    max_ts = jnp.asarray(max_ts)
    extent = max_ts - min_ts
    if extent < 0:
        raise ValueError("max_ts must not be less than min_ts")
    if extent == 0:
        return 0

    def min_diff(arr):
        diffs = jnp.diff(arr)
        return jnp.min(
            jnp.where(diffs > 0, diffs, jnp.inf),
            initial=jnp.inf,
        )

    min_diff = min(min_diff(arr) for arr in timestamps)
    if not jnp.isfinite(min_diff):
        return 0

    significand, exp = jnp.frexp(min_diff / extent)
    resolution = max(0, 1 - int(exp))

    # The support must extend strictly beyond the maximum timestamp. When the
    # minimum relative separation is exactly a power of two, a finest interval
    # of the same width therefore ceases to separate the points after that
    # extension. Use one additional level in this boundary case.
    if significand == 0.5:
        resolution += 1

    return resolution


def _compute_increment_stream_support(
    min_timestamp: ArrayLike,
    max_timestamp: ArrayLike,
    resolution: int,
    interval_type: IntervalType,
    time_dtype: jnp.dtype,
) -> RealInterval:
    """Compute a resolution-aligned support containing all timestamps.

    The endpoint excluded by ``interval_type`` is moved to the outer boundary
    of the dyadic interval containing the corresponding extreme timestamp. The
    included endpoint remains equal to the other extreme timestamp.

    :param min_timestamp: Smallest timestamp in the input data.
    :param max_timestamp: Largest timestamp in the input data.
    :param resolution: Resolution of the finest dyadic cache level.
    :param interval_type: Endpoint convention of the resulting support.
    :param time_dtype: Dtype used to represent the support endpoints.
    :return: A real interval containing both timestamp extrema.
    """
    min_timestamp = jnp.asarray(min_timestamp, dtype=time_dtype)
    max_timestamp = jnp.asarray(max_timestamp, dtype=time_dtype)

    if interval_type == IntervalType.ClOpen:
        inf = min_timestamp
        k = jnp.floor(jnp.ldexp(max_timestamp, resolution))
        sup = jnp.ldexp(k + 1, -resolution).astype(time_dtype)
    else:  # interval_type == IntervalType.OpenCl
        sup = max_timestamp
        k = jnp.ceil(jnp.ldexp(min_timestamp, resolution))
        inf = jnp.ldexp(k - 1, -resolution).astype(time_dtype)

    return RealInterval(inf, sup, interval_type)


def _check_times_and_data_consistent_for_stream(
    index: int,
    timestamps: jax.Array,
    data: jax.Array,
    input_data_basis_size: int | None,
    data_dim: int | None,
    batch_dims: list[int] | None,
):
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be held in 1D arrays")

    time_len = timestamps.shape[0]
    if time_len == 0:
        raise ValueError(f"timestamp array at index {index} must not be empty")

    if data.ndim < 2:
        raise ValueError("data must have at least two dimensions")

    time, *batch, payload = data.shape
    if time != time_len:
        raise ValueError(
            f"time dimension mismatch at index {index}: expected {time_len}, got {time}"
        )

    if batch_dims is not None and batch_dims != batch:
        raise ValueError(
            f"Batch dimension mismatch at index {index}: expected {batch_dims}, got {batch}"
        )

    if input_data_basis_size is not None and payload > input_data_basis_size:
        raise ValueError(
            f"data dimension {payload} is incompatible with the specified data basis with size {input_data_basis_size}"
        )
    elif data_dim is not None and payload != data_dim:
        raise ValueError(
            f"unable to determine appropriate data basis: inconsistent data dimensions at index {index}"
        )


@jax.tree_util.register_pytree_node_class
class LieIncrementStream(Stream[Lie, FreeTensor]):
    """Represent a stream using a contiguous cache of dyadic log signatures.

    For resolution ``R``, ``cache`` has shape
    ``(2 ** (R + 1), *batch_dims, lie_basis.size())``. Its first axis packs log
    signatures over dyadic intervals from resolution ``R`` down to zero. The
    final entry on that axis is unused and should be zero.

    Only left-closed, right-open dyadic caches are currently supported. Empty
    intrinsic batch dimensions are permitted.

    :param cache: Packed dyadic log-signature cache.
    :param lie_basis: Basis of the cached log signatures.
    :param resolution: Finest dyadic resolution represented by ``cache``.
    :param support: Time interval represented by the unit dyadic cache. If
        omitted, use ``[0, 1)``.
    :param group_basis: Tensor basis used for signature results. If omitted,
        derive it from ``lie_basis``.
    :param interval_type: Endpoint convention of the cached intervals. Only
        :attr:`IntervalType.ClOpen` is supported.
    :raises ValueError: If the interval convention is unsupported or the cache
        rank, length, or trailing Lie dimension is invalid.
    """

    _cache: jax.Array
    _lie_basis: LieBasis
    _group_basis: TensorBasis
    _support: Interval
    _resolution: int
    _interval_type: IntervalType
    __base_stream__: Stream[Lie, FreeTensor]

    @staticmethod
    def _cache_length_from_resolution(resolution: int) -> int:
        return 1 << (int(resolution) + 1)

    def __init__(
        self,
        cache: jax.Array,
        lie_basis: LieBasis,
        resolution: int,
        support: Interval | None = None,
        group_basis: TensorBasis | None = None,
        interval_type: IntervalType = IntervalType.ClOpen,
    ):
        if interval_type != IntervalType.ClOpen:
            raise ValueError("LieIncrementStream only supports ClOpen dyadic caches")

        if cache.ndim < 2:
            raise ValueError("cache must have shape (cache_length, ..., lie_dim)")

        lie_dim = int(lie_basis.size())
        if cache.shape[-1] != lie_dim:
            raise ValueError(
                f"cache lie dimension mismatch: expected {lie_dim}, got {cache.shape[-1]}"
            )

        cache_length = int(cache.shape[0])
        expected_length = self._cache_length_from_resolution(resolution)
        if cache_length != expected_length:
            raise ValueError(
                f"cache length mismatch for resolution {resolution}: "
                f"expected {expected_length}, got {cache_length}"
            )

        self._cache = cache
        self._lie_basis = lie_basis
        self._group_basis = group_basis or to_tensor_basis(lie_basis)
        self._support = support or RealInterval(0.0, 1.0, IntervalType.ClOpen)
        self._resolution = int(resolution)
        self._interval_type = interval_type

    def tree_flatten(self):
        """Flatten the stream according to the JAX pytree protocol."""
        children = (self._cache, self._support)
        aux_data = (
            self._lie_basis,
            self._group_basis,
            self._resolution,
            self._interval_type,
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Reconstruct a stream from its JAX pytree representation.

        :param aux_data: Static basis, resolution, and interval metadata.
        :param children: Dynamic cache and support values.
        :return: The reconstructed stream.
        """
        cache, support = children
        lie_basis, group_basis, resolution, interval_type = aux_data
        return cls(cache, lie_basis, resolution, support, group_basis, interval_type)

    @staticmethod
    def _stream_to_cache(
        stream: Stream,
        resolution: int,
        interval_type: IntervalType = IntervalType.ClOpen,
    ) -> jnp.ndarray:

        inf = stream.support.inf
        scale_factor = stream.support.sup - inf

        def reparam(di):
            return RealInterval(
                di.inf * scale_factor + inf,
                di.sup * scale_factor + inf,
                interval_type,
            )

        def f(k, r):
            di = DyadicInterval(k, r, interval_type)
            query = reparam(di)
            return stream.log_signature(query)

        finest = jnp.stack(
            [f(k, resolution).data for k in range(1 << resolution)],
            axis=0,
        )
        finest = jnp.expand_dims(finest, axis=1)

        return _extend_from_finest_level(
            finest,
            resolution=resolution,
            cache_lie_basis=stream.lie_basis,
            squeeze_leading_dimension=False,
        )

    @classmethod
    def from_stream(
        cls: type[T], stream: Stream[Lie, FreeTensor], resolution: int
    ) -> T:
        """Construct a dyadic cache from another stream.

        If ``stream`` supplies ``__dyadic_cache__``, that provider is used.
        Otherwise, the source is queried on every finest-level dyadic interval
        and the coarser cache levels are built from those results. The source
        bases, support, dtype, and intrinsic batch dimensions are preserved.

        :param stream: Source stream to cache.
        :param resolution: Positive finest resolution for the new cache.
        :return: A stream whose queries are evaluated from the dyadic cache.
        :raises ValueError: If ``resolution`` is not positive or the resulting
            cache is incompatible with the source basis.
        """
        lie_basis = cast(LieBasis, stream.lie_basis)
        group_basis = cast(TensorBasis, stream.group_basis)
        support = stream.support

        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")

        if (fun := getattr(stream, "__dyadic_cache__", None)) is not None:
            cache = jnp.asarray(fun(resolution))
        else:
            cache = cls._stream_to_cache(stream, resolution)

        new_stream = cls(
            cache=cache,
            lie_basis=lie_basis,
            support=support,
            group_basis=group_basis,
            resolution=resolution,
        )

        new_stream.__base_stream__ = stream

        return new_stream

    @classmethod
    def from_increments(
        cls: type[T],
        timestamps: ArrayLike | list[jax.Array],
        data: ArrayLike | list[jax.Array],
        *,
        resolution: int | None,
        input_data_basis: LieBasis | None,
        lie_basis: LieBasis | None,
        interval_type=IntervalType.ClOpen,
        data_dtype: jnp.dtype | None = None,
        time_dtype: jnp.dtype = jnp.float32.dtype,
        dyadic_integer_type: jnp.dtype = jnp.int32.dtype,
        **kwargs,
    ) -> T:
        """Construct a dyadic stream from timestamped Lie increments.

        Each data array has shape ``(T, *batch_dims, L)``. Its leading dimension
        corresponds to the associated one-dimensional timestamp array and its
        trailing dimension contains coefficients in ``input_data_basis``. A list
        of timestamp/data pairs constructs an additional stream batch dimension;
        all data arrays in the list must have the same intrinsic batch shape.

        Increments are sorted by timestamp and combined in their original order
        when multiple timestamps occupy the same finest-level dyadic bucket.
        Timestamp arrays and the resulting support are treated as
        nondifferentiable; gradients may flow through the increment data.

        ``resolution`` determines the cache shape and must be static during JIT
        compilation. Automatic resolution selection by passing ``None`` is
        deprecated because it depends on concrete timestamp values and therefore
        cannot be performed inside a general JIT trace. Use
        :func:`compute_separating_resolution` outside the compiled function,
        choose the desired resolution, and pass that integer explicitly.

        :param timestamps: A one-dimensional timestamp array, or a list of such
            arrays corresponding to ``data``.
        :param data: An increment array with shape ``(T, *batch_dims, L)``, or a
            list of arrays corresponding to ``timestamps``.
        :param resolution: Static dyadic cache resolution. Passing ``None``
            currently selects a resolution automatically but is deprecated.
        :param input_data_basis: Basis describing the trailing dimension of the
            input data. Pass ``None`` to infer a depth-one Lie basis from that
            dimension. A shorter trailing dimension is zero-padded to the
            specified basis size.
        :param lie_basis: Basis used for the cached log signatures. Pass ``None``
            to use a depth-two basis with the input width.
        :param interval_type: Endpoint convention for timestamps and queries.
            Currently only :attr:`IntervalType.ClOpen` caches are supported.
        :param data_dtype: Optional dtype for the increment data and cache. If
            omitted, it is inferred from all data arrays.
        :param time_dtype: Floating dtype used to normalize timestamp values.
        :param dyadic_integer_type: Integer dtype used for dyadic bucket indices.
        :param kwargs: Additional keyword arguments forwarded to the constructor.
        :return: A stream containing the timestamped increments in a dyadic cache.
        :raises ValueError: If timestamp and data lists are empty or have different
            lengths, if their shapes are incompatible, or if their basis dimensions
            are invalid.
        :warns DeprecationWarning: If ``resolution`` is ``None``.
        """
        if resolution is None:
            warnings.warn(
                "Automatic resolution selection in "
                "LieIncrementStream.from_increments is deprecated; call "
                "compute_separating_resolution(timestamps) explicitly and pass "
                "the selected resolution instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        if isinstance(timestamps, list):
            time_arrays = [jax.lax.stop_gradient(jnp.asarray(ts)) for ts in timestamps]
            squeeze_leading = False
        else:
            time_arrays = [jax.lax.stop_gradient(jnp.asarray(timestamps))]
            squeeze_leading = True

        if isinstance(data, list):
            data_arrays = [jnp.asarray(ds) for ds in data]
        else:
            data_arrays = [jnp.asarray(data)]

        if not time_arrays or not data_arrays:
            raise ValueError("timestamps and data cannot be empty")

        num_sources = len(time_arrays)
        if not len(data_arrays) == num_sources:
            raise ValueError("timestamps and data must be the same length")

        # TODO: Currently this check requires that all data arrays have the same batch dimensions
        # but this is perhaps not quite the behaviour we want. It makes sense to concatenate
        # along the initial batching dimension if all the trailing entries match.
        ts = time_arrays[0]
        ds = data_arrays[0]
        if ts.ndim != 1:
            raise ValueError("timestamps must be held in 1D arrays")

        input_data_basis_size = (
            None if input_data_basis is None else input_data_basis.size()
        )
        _check_times_and_data_consistent_for_stream(
            0, ts, ds, input_data_basis_size, None, None
        )

        min_timestamp = jnp.min(ts)
        max_timestamp = jnp.max(ts)

        _, *batch_dims, data_dim = ds.shape
        data_array_dtype = ds.dtype

        for i in range(1, num_sources):
            ts = time_arrays[i]
            ds = data_arrays[i]

            _check_times_and_data_consistent_for_stream(
                i, ts, ds, input_data_basis_size, data_dim, batch_dims
            )

            min_timestamp = jnp.minimum(min_timestamp, jnp.min(ts))
            max_timestamp = jnp.maximum(max_timestamp, jnp.max(ts))
            data_array_dtype = jnp.result_type(data_array_dtype, ds.dtype)

        min_timestamp = min_timestamp.astype(time_dtype)
        max_timestamp = max_timestamp.astype(time_dtype)

        dtype = data_dtype or data_array_dtype
        input_data_basis = input_data_basis or LieBasis(width=data_dim, depth=1)
        basis_size = input_data_basis.size()

        for i in range(len(time_arrays)):
            ts = time_arrays[i]
            ds = data_arrays[i]
            order = jnp.argsort(ts, stable=True)
            time_arrays[i] = ts[order]

            *shape, l_dim = ds.shape
            padding = [(0, 0)] * len(shape) + [(0, basis_size - l_dim)]
            data_arrays[i] = jnp.pad(ds[order, ...].astype(dtype), padding)

        if lie_basis is None:
            lie_basis = LieBasis(width=input_data_basis.width, depth=2)

        # Now sort out the support and scale the data
        if resolution is None:
            resolution = compute_separating_resolution(
                time_arrays, min_timestamp, max_timestamp, sorted_arrays=True
            )

        support = _compute_increment_stream_support(
            min_timestamp,
            max_timestamp,
            resolution,
            interval_type,
            time_dtype,
        )

        # Adjust the timestamps so they lie in the unit interval
        sf = (support.sup - support.inf).astype(time_dtype)
        shift = support.inf.astype(time_dtype)
        time_arrays = [(ts.astype(time_dtype) - shift) / sf for ts in time_arrays]

        tensor_basis = to_tensor_basis(lie_basis)

        rounder = jnp.floor if interval_type == IntervalType.ClOpen else jnp.ceil
        k_arrays = [
            rounder(jnp.ldexp(ts, resolution)).astype(dyadic_integer_type)
            for ts in time_arrays
        ]

        base = jnp.stack(
            [
                _make_finest_increment_level(
                    ks,
                    ds,
                    resolution=resolution,
                    cache_lie_basis=lie_basis,
                    input_lie_basis=input_data_basis,
                )
                for ks, ds in zip(k_arrays, data_arrays, strict=True)
            ],
            axis=1,
        )

        cache = _extend_from_finest_level(
            base,
            resolution=resolution,
            cache_lie_basis=lie_basis,
            squeeze_leading_dimension=squeeze_leading,
        )

        return cls(
            cache,
            lie_basis,
            resolution,
            support=support,
            group_basis=tensor_basis,
            interval_type=interval_type,
            **kwargs,
        )

    @property
    def lie_basis(self) -> LieBasis:
        """Return the basis of log-signature results."""
        return self._lie_basis

    @property
    def group_basis(self) -> TensorBasis:
        """Return the basis of signature results."""
        return self._group_basis

    @property
    def support(self) -> Interval:
        """Return the time interval represented by the stream."""
        return self._support

    @property
    def dtype(self):
        """Return the dtype of the cached coefficients."""
        return self._cache.dtype

    @property
    def batch_dims(self) -> tuple[int, ...]:
        """Return the intrinsic batch shape of the stream."""
        return self._cache.shape[1:-1]

    def __getitem__(self, index) -> Self:
        """Select from the intrinsic batch dimensions of the stream.

        The cache axis and trailing Lie coordinate axis are not indexed.

        :param index: NumPy-style index applied to ``batch_dims``.
        :return: A stream with the selected intrinsic batch dimensions.
        """
        cache = _index_stream_batch(self._cache, index)
        return type(self)(
            cache,
            self._lie_basis,
            self._resolution,
            support=self._support,
            group_basis=self._group_basis,
            interval_type=self._interval_type,
        )

    @property
    def resolution(self) -> int:
        """Return the finest dyadic resolution stored in the cache."""
        return self._resolution

    def _zero_log_signature(self) -> Lie:
        return Lie(jnp.zeros_like(self._cache[-1, ...]), self._lie_basis)

    def _query_dyadic(self, k: int, n: int) -> Lie:
        level_start = (1 << (self._resolution + 1)) - (1 << (n + 1))
        return Lie(self._cache[level_start + k, ...], self._lie_basis)

    def _reparamterise(self, interval: Interval) -> RealInterval:
        inf = self.support.inf
        length = self.support.sup - self.support.inf

        return RealInterval(
            (interval.inf - inf) / length,
            (interval.sup - inf) / length,
            interval.interval_type,
        )

    def log_signature(self, interval: Interval | None = None) -> Lie:
        """Compute the log signature over an interval.

        The interval is clipped to the stream support before querying. Empty
        intervals and intervals outside the support produce the zero Lie
        element. Endpoint values are treated as nondifferentiable.

        If the broadcast endpoint shape is ``query_batch_dims``, the returned
        data has shape
        ``(*query_batch_dims, *batch_dims, lie_basis.size())``. Empty query and
        intrinsic batch dimensions are supported.

        :param interval: Interval or batch of intervals to query. If omitted,
            query the complete stream support.
        :return: Log signatures in ``lie_basis`` with query batch dimensions
            preceding the intrinsic stream batch dimensions.
        """
        if interval is None:
            interval = self._support

        inf = jax.lax.stop_gradient(jnp.asarray(interval.inf))
        sup = jax.lax.stop_gradient(jnp.asarray(interval.sup))

        support_inf = jax.lax.stop_gradient(jnp.asarray(self._support.inf))
        support_sup = jax.lax.stop_gradient(jnp.asarray(self._support.sup))
        clipped_inf = jnp.clip(inf, support_inf, support_sup)
        clipped_sup = jnp.clip(sup, support_inf, support_sup)
        reparam_inf = (clipped_inf - support_inf) / (support_sup - support_inf)
        reparam_sup = (clipped_sup - support_inf) / (support_sup - support_inf)

        context = _QueryContext(
            self._cache, self._lie_basis, self._lie_basis, self._group_basis
        )

        result = dyadic_query(
            RealInterval(reparam_inf, reparam_sup, interval.interval_type),
            self._resolution,
            _dyadic_query_init_lie,
            _dyadic_tree_get_lie,
            _dyadic_tree_get_lie,
            _tree_lie_combine,
            self._interval_type,
            context=context,
        )

        return result

    def signature(
        self,
        interval: Interval | None = None,
    ) -> FreeTensor:
        """Compute the signature over an interval.

        This exponentiates :meth:`log_signature` in ``group_basis``. Consequently,
        query batch dimensions precede intrinsic stream batch dimensions, and an
        empty or out-of-support interval produces the tensor identity.

        :param interval: Interval or batch of intervals to query. If omitted,
            query the complete stream support.
        :return: Signatures in ``group_basis`` with query batch dimensions
            preceding the intrinsic stream batch dimensions.
        """
        log_sig = self.log_signature(interval)
        tensor = lie_to_tensor(log_sig)
        return ft_exp(tensor, out_basis=self._group_basis)
