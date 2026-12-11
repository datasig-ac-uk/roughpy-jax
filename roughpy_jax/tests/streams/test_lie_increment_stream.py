import math
from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest

import roughpy_jax as rpj
from roughpy_jax.algebra import LieBasis, TensorBasis
from roughpy_jax.intervals import IntervalType, Partition, RealInterval
from roughpy_jax.streams import (
    LieIncrementStream,
    PiecewiseAbelianStream,
    compute_separating_resolution,
)
from roughpy_jax.streams.lie_increment_stream import (
    _compute_increment_stream_support,
)


@pytest.mark.parametrize(
    ("min_timestamp", "max_timestamp", "interval_type"),
    [
        (0.1, 1.0, IntervalType.ClOpen),
        (0.1, 0.9, IntervalType.ClOpen),
        (-1.0, -0.1, IntervalType.ClOpen),
        (0.0, 1.0, IntervalType.OpenCl),
        (0.1, 0.9, IntervalType.OpenCl),
        (-0.9, -0.1, IntervalType.OpenCl),
    ],
)
@pytest.mark.parametrize("time_dtype", [jnp.float32, jnp.float64])
def test_compute_increment_stream_support_contains_timestamp_extrema(
    min_timestamp, max_timestamp, interval_type, time_dtype
):
    min_timestamp = jnp.asarray(min_timestamp, dtype=time_dtype)
    max_timestamp = jnp.asarray(max_timestamp, dtype=time_dtype)
    support = _compute_increment_stream_support(
        min_timestamp,
        max_timestamp,
        resolution=2,
        interval_type=interval_type,
        time_dtype=jnp.dtype(time_dtype),
    )

    assert support.interval_type == interval_type
    assert support.inf.dtype == time_dtype
    assert support.sup.dtype == time_dtype

    if interval_type == IntervalType.ClOpen:
        assert support.inf <= min_timestamp <= max_timestamp < support.sup
    else:
        assert support.inf < min_timestamp <= max_timestamp <= support.sup


@pytest.mark.parametrize(
    ("timestamps", "expected"),
    [
        (jnp.array([0.0, 0.25, 0.5, 0.75, 1.0]), 3),
        (jnp.array([0.0, 0.2, 0.5, 1.0]), 3),
        (jnp.array([1.0, 0.25, 0.0, 0.25, 0.5]), 3),
        (jnp.array([5.0, 5.5, 6.0, 6.5, 7.0]), 3),
    ],
)
def test_compute_separating_resolution(timestamps, expected):
    assert compute_separating_resolution([timestamps]) == expected


def test_compute_separating_resolution_uses_all_timestamp_arrays():
    timestamps = [
        jnp.array([0.0, 0.5, 1.0]),
        jnp.array([0.0, 0.125, 1.0]),
    ]

    assert compute_separating_resolution(timestamps) == 4


def test_compute_separating_resolution_accepts_precomputed_extents():
    timestamps = [jnp.array([2.0, 3.0])]

    assert (
        compute_separating_resolution(
            timestamps,
            min_ts=0.0,
            max_ts=4.0,
            sorted_arrays=True,
        )
        == 3
    )


@pytest.mark.parametrize(
    "timestamps",
    [
        [jnp.array([0.0])],
        [jnp.array([0.0, 0.0, 0.0])],
        [jnp.array([0.0]), jnp.array([1.0])],
    ],
)
def test_compute_separating_resolution_is_zero_without_distinct_pairs(timestamps):
    assert compute_separating_resolution(timestamps) == 0


def test_compute_separating_resolution_rejects_empty_input():
    with pytest.raises(ValueError, match="timestamps must not be empty"):
        compute_separating_resolution([])

    with pytest.raises(ValueError, match="timestamp arrays must not be empty"):
        compute_separating_resolution([jnp.array([])])


def _batched_lie_increment_stream(batch_dims=(2, 3)):
    resolution = 2
    lie_basis = LieBasis(width=2, depth=2)
    group_basis = rpj.to_tensor_basis(lie_basis)
    support = RealInterval(2.0, 5.0, IntervalType.ClOpen)
    cache_length = 1 << (resolution + 1)
    size = cache_length * math.prod(batch_dims) * lie_basis.size()
    cache = jnp.arange(size, dtype=jnp.float32).reshape(
        cache_length, *batch_dims, lie_basis.size()
    )
    return LieIncrementStream(
        cache,
        lie_basis,
        resolution,
        support=support,
        group_basis=group_basis,
    )


def test_constructor_rejects_opencl_cache():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((4, lie_basis.size()), dtype=jnp.float32)

    with pytest.raises(ValueError, match="only supports ClOpen dyadic caches"):
        LieIncrementStream(
            cache,
            lie_basis,
            resolution=1,
            interval_type=IntervalType.OpenCl,
        )


def test_getitem_indexes_only_batch_dimensions():
    stream = _batched_lie_increment_stream((2, 3))

    selected = stream[0]

    assert selected.batch_dims == (3,)
    assert jnp.array_equal(selected._cache, stream._cache[:, 0, :, :])
    assert selected.lie_basis == stream.lie_basis
    assert selected.group_basis == stream.group_basis
    assert selected.support == stream.support
    assert selected.resolution == stream.resolution


def test_getitem_supports_ellipsis():
    stream = _batched_lie_increment_stream((2, 3))

    selected = stream[..., 1]

    assert selected.batch_dims == (2,)
    assert jnp.array_equal(selected._cache, stream._cache[:, :, 1, :])


def test_getitem_preserves_structural_axes_with_advanced_indices():
    stream = _batched_lie_increment_stream((2, 3, 2))
    index = (jnp.array([0, 1]), slice(None), jnp.array([1, 0]))

    selected = stream[index]
    expected = jax.vmap(lambda cache_entry: cache_entry[index])(stream._cache)

    assert selected._cache.shape[0] == stream._cache.shape[0]
    assert jnp.array_equal(selected._cache, expected)


def test_getitem_supports_empty_batch():
    stream = _batched_lie_increment_stream((2, 3))

    selected = stream[0:0]

    assert selected.batch_dims == (0, 3)
    assert selected._cache.shape == (
        stream._cache.shape[0],
        0,
        3,
        stream.lie_basis.size(),
    )
    assert jnp.array_equal(selected._cache, stream._cache[:, 0:0, :, :])


def test_getitem_can_produce_unbatched_stream():
    stream = _batched_lie_increment_stream((2, 3))

    selected = stream[0, 1]

    assert selected.batch_dims == ()
    assert jnp.array_equal(selected._cache, stream._cache[:, 0, 1, :])


def test_log_signature_supports_empty_intrinsic_batch():
    stream = _batched_lie_increment_stream((2, 0))

    result = stream.log_signature(RealInterval(2.0, 3.0, IntervalType.ClOpen))

    assert result.batch_shape == (2, 0)
    assert result.data.shape == (2, 0, stream.lie_basis.size())


def test_log_signature_supports_empty_query_batch():
    stream = _batched_lie_increment_stream((2,))
    query = RealInterval(
        jnp.empty((0,), dtype=jnp.float32),
        jnp.empty((0,), dtype=jnp.float32),
        IntervalType.ClOpen,
    )

    result = stream.log_signature(query)

    assert result.batch_shape == (0, 2)
    assert result.data.shape == (0, 2, stream.lie_basis.size())


def test_pytree_round_trip_preserves_stream_data_and_metadata():
    lie_basis = LieBasis(width=1, depth=1)
    group_basis = TensorBasis(width=1, depth=1)
    cache = jnp.arange(16, dtype=jnp.float32).reshape(8, 2, 1)
    support = RealInterval(2.0, 5.0, IntervalType.ClOpen)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        resolution=2,
        support=support,
        group_basis=group_basis,
    )

    leaves, treedef = jax.tree_util.tree_flatten(stream)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert len(leaves) == 3
    assert isinstance(rebuilt, LieIncrementStream)
    assert rebuilt.lie_basis == lie_basis
    assert rebuilt.group_basis == group_basis
    assert rebuilt.resolution == 2
    assert rebuilt.support == support
    assert rebuilt.batch_dims == (2,)
    assert rebuilt.dtype == jnp.float32
    assert jnp.array_equal(rebuilt._cache, cache)


def test_pytree_stream_can_be_passed_to_jit():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.array(
        [[1.0], [2.0], [4.0], [8.0], [3.0], [12.0], [15.0], [0.0]],
        dtype=jnp.float32,
    )
    stream = LieIncrementStream(
        cache,
        lie_basis,
        resolution=2,
        support=RealInterval(2.0, 4.0, IntervalType.ClOpen),
    )

    @jax.jit
    def query(candidate, inf, sup):
        interval = RealInterval(inf, sup, IntervalType.ClOpen)
        return candidate.log_signature(interval).data

    actual = query(stream, jnp.asarray(2.0), jnp.asarray(3.0))

    assert jnp.allclose(actual, jnp.asarray([3.0]))


def test_from_stream_rejects_nonpositive_resolution():
    class DummyStream:
        lie_basis = LieBasis(width=1, depth=1)
        group_basis = TensorBasis(width=1, depth=1)
        support = RealInterval(0.0, 1.0, IntervalType.ClOpen)

        def log_signature(self, interval):
            pass

        def signature(self, interval):
            pass

    with pytest.raises(ValueError, match="resolution must be positive"):
        LieIncrementStream.from_stream(cast(Any, DummyStream()), resolution=0)


def test_from_stream_uses_stream_dyadic_cache_provider():
    class DummyStream:
        def __init__(self):
            self.lie_basis = LieBasis(width=1, depth=1)
            self.group_basis = TensorBasis(width=1, depth=1)
            self.support = RealInterval(0.0, 1.0, IntervalType.ClOpen)

        def log_signature(self, interval):
            pass

        def signature(self, interval):
            pass

        def __dyadic_cache__(self, resolution: int):
            return jnp.zeros(
                (1 << (resolution + 1), self.lie_basis.size()), dtype=jnp.float32
            )

    src = DummyStream()
    result = LieIncrementStream.from_stream(cast(Any, src), resolution=4)

    assert isinstance(result, LieIncrementStream)
    assert result.resolution == 4
    assert result.support == src.support
    assert result.lie_basis == src.lie_basis
    assert result.group_basis == src.group_basis
    assert result.__base_stream__ is src

    log_sig = result.log_signature(src.support)
    sig = result.signature(src.support)

    assert jnp.allclose(log_sig.data, rpj.Lie.zero(src.lie_basis).data)
    assert jnp.allclose(sig.data, rpj.FreeTensor.identity(src.group_basis).data)


def test_from_stream_falls_back_to_stream_to_cache(monkeypatch):
    class DummyStream:
        def __init__(self):
            self.lie_basis = LieBasis(width=1, depth=1)
            self.group_basis = TensorBasis(width=1, depth=1)
            self.support = RealInterval(0.0, 1.0, IntervalType.ClOpen)

        def log_signature(self, interval):
            pass

        def signature(self, interval):
            pass

    src = DummyStream()
    captured = {}

    def fake_stream_to_cache(stream, resolution, interval_type=IntervalType.ClOpen):
        captured["stream"] = stream
        captured["resolution"] = resolution
        captured["interval_type"] = interval_type
        return jnp.zeros(
            (1 << (resolution + 1), src.lie_basis.size()), dtype=jnp.float32
        )

    monkeypatch.setattr(
        LieIncrementStream, "_stream_to_cache", staticmethod(fake_stream_to_cache)
    )

    result = LieIncrementStream.from_stream(cast(Any, src), resolution=3)
    assert isinstance(result, LieIncrementStream)
    assert result.resolution == 3
    assert captured["stream"] is src
    assert captured["resolution"] == 3
    assert captured["interval_type"] == IntervalType.ClOpen

    log_sig = result.log_signature(src.support)
    sig = result.signature(src.support)

    assert jnp.allclose(log_sig.data, rpj.Lie.zero(src.lie_basis).data)
    assert jnp.allclose(sig.data, rpj.FreeTensor.identity(src.group_basis).data)


def test_from_stream_constructs_equivalent_lie_increment_stream():
    lie_basis = LieBasis(width=2, depth=2)
    group_basis = rpj.to_tensor_basis(lie_basis)
    partition = Partition([0.0, 1.0, 2.0], IntervalType.ClOpen)

    l1 = rpj.Lie(jnp.array([0.0, 0.3, -0.2], dtype=jnp.float64), lie_basis)
    l2 = rpj.Lie(jnp.array([0.0, -0.1, 0.4], dtype=jnp.float64), lie_basis)
    src = PiecewiseAbelianStream(
        jnp.stack((l1.data, l2.data)),
        partition,
        lie_basis,
        group_basis,
    )

    result = LieIncrementStream.from_stream(src, resolution=3)

    assert isinstance(result, LieIncrementStream)
    assert result.resolution == 3
    assert result.support == src.support
    assert result.lie_basis == src.lie_basis
    assert result.group_basis == src.group_basis
    assert result.__base_stream__ is src

    intervals = [
        RealInterval(0.0, 1.0, IntervalType.ClOpen),
        RealInterval(1.0, 2.0, IntervalType.ClOpen),
        RealInterval(0.5, 1.5, IntervalType.ClOpen),
        RealInterval(0.0, 2.0, IntervalType.ClOpen),
    ]
    for interval in intervals:
        expected = src.log_signature(interval)
        actual = result.log_signature(interval)
        assert jnp.allclose(actual.data, expected.data, atol=1e-6)

        expected_sig = src.signature(interval)
        actual_sig = result.signature(interval)
        assert jnp.allclose(actual_sig.data, expected_sig.data, atol=1e-6)


def test_log_signature_accepts_singleton_array_interval_endpoints():
    lie_basis = LieBasis(width=2, depth=2)
    group_basis = rpj.to_tensor_basis(lie_basis)
    partition = Partition([0.0, 1.0, 2.0], IntervalType.ClOpen)

    l1 = rpj.Lie(jnp.array([0.0, 0.3, -0.2], dtype=jnp.float64), lie_basis)
    l2 = rpj.Lie(jnp.array([0.0, -0.1, 0.4], dtype=jnp.float64), lie_basis)
    src = PiecewiseAbelianStream(
        jnp.stack((l1.data, l2.data)),
        partition,
        lie_basis,
        group_basis,
    )
    stream = LieIncrementStream.from_stream(src, resolution=3)

    query = RealInterval(
        jnp.array([0.5], dtype=jnp.float64),
        jnp.array([1.5], dtype=jnp.float64),
        IntervalType.ClOpen,
    )

    actual_log = stream.log_signature(query)
    actual_sig = stream.signature(query)

    expected_query = RealInterval(0.5, 1.5, IntervalType.ClOpen)
    expected_log = stream.log_signature(expected_query)
    expected_sig = stream.signature(expected_query)

    assert jnp.allclose(actual_log.data, expected_log.data, atol=1e-6)
    assert jnp.allclose(actual_sig.data, expected_sig.data, atol=1e-6)


def test_batched_log_signature_and_signature_match_individual_queries():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((16, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[:8, 0].set(jnp.arange(1, 9, dtype=jnp.float32))
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=3,
    )

    query = RealInterval(
        jnp.array([0.0, 0.25, 0.5], dtype=jnp.float32),
        jnp.array([0.25, 0.75, 1.0], dtype=jnp.float32),
        IntervalType.ClOpen,
    )

    batched_log = stream.log_signature(query)
    batched_sig = stream.signature(query)

    for i in range(3):
        scalar_query = RealInterval(query.inf[i], query.sup[i], query.interval_type)
        assert jnp.allclose(
            batched_log.data[i], stream.log_signature(scalar_query).data
        )
        assert jnp.allclose(batched_sig.data[i], stream.signature(scalar_query).data)


def test_query_batch_dimensions_precede_stream_batch_dimensions():
    lie_basis = LieBasis(width=1, depth=1)
    resolution = 2
    stream_batch_dims = (2, 3)
    finest = jnp.arange(
        1,
        1 + (1 << resolution) * 2 * 3,
        dtype=jnp.float32,
    ).reshape(1 << resolution, *stream_batch_dims, lie_basis.size())
    next_level = finest.reshape(2, 2, *stream_batch_dims, 1).sum(axis=1)
    root = next_level.sum(axis=0, keepdims=True)
    zero = jnp.zeros((1, *stream_batch_dims, 1), dtype=jnp.float32)
    cache = jnp.concatenate((finest, next_level, root, zero), axis=0)
    stream = LieIncrementStream(cache, lie_basis, resolution=resolution)

    bucket_indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    query = RealInterval(
        bucket_indices / float(1 << resolution),
        (bucket_indices + 1) / float(1 << resolution),
        IntervalType.ClOpen,
    )

    result = stream.log_signature(query)

    assert result.data.shape == (2, 2, *stream_batch_dims, lie_basis.size())
    assert jnp.allclose(result.data, finest[bucket_indices])


def test_log_signature_without_interval_uses_support():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.array([[1.0], [2.0], [3.0], [0.0]], dtype=jnp.float32)
    support = RealInterval(1.0, 3.0, IntervalType.ClOpen)
    stream = LieIncrementStream(cache, lie_basis, support=support, resolution=1)

    result = stream.log_signature()

    assert jnp.allclose(result.data, jnp.asarray([3.0], dtype=jnp.float32))


def test_log_signature_of_empty_interval_returns_zero():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.array([[1.0], [2.0], [3.0], [0.0]], dtype=jnp.float32)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=1,
    )

    result = stream.log_signature(RealInterval(0.5, 0.5, IntervalType.ClOpen))

    assert jnp.allclose(result.data, rpj.Lie.zero(lie_basis).data)


@pytest.mark.parametrize("interval_type", list(IntervalType))
def test_log_signature_outside_support_returns_zero(interval_type):
    lie_basis = LieBasis(width=1, depth=1)
    stream_batch_dims = (2, 3)
    cache = jnp.ones((4, *stream_batch_dims, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[-1].set(0.0)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(2.0, 4.0, IntervalType.ClOpen),
        resolution=1,
    )
    query = RealInterval(
        jnp.array([-2.0, 4.0, 5.0], dtype=jnp.float32),
        jnp.array([-1.0, 5.0, 8.0], dtype=jnp.float32),
        interval_type,
    )

    result = stream.log_signature(query)

    assert result.data.shape == (3, *stream_batch_dims, lie_basis.size())
    assert jnp.allclose(result.data, jnp.zeros_like(result.data))


@pytest.mark.parametrize(
    ("query", "clipped", "expected_data"),
    [
        (
            RealInterval(0.0, 2.1, IntervalType.ClOpen),
            RealInterval(1.0, 2.1, IntervalType.ClOpen),
            7.0,
        ),
        (
            RealInterval(1.9, 4.0, IntervalType.ClOpen),
            RealInterval(1.9, 3.0, IntervalType.ClOpen),
            12.0,
        ),
    ],
)
def test_log_signature_partially_overlapping_support_is_clipped(
    query,
    clipped,
    expected_data,
):
    lie_basis = LieBasis(width=1, depth=1)
    finest = jnp.array([[1.0], [2.0], [4.0], [8.0]], dtype=jnp.float32)
    cache = jnp.concatenate(
        (
            finest,
            jnp.array([[3.0], [12.0]], dtype=jnp.float32),
            jnp.array([[15.0], [0.0]], dtype=jnp.float32),
        ),
        axis=0,
    )
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(1.0, 3.0, IntervalType.ClOpen),
        resolution=2,
    )

    actual = stream.log_signature(query)
    expected = stream.log_signature(clipped)

    assert jnp.allclose(actual.data, expected.data)
    assert jnp.allclose(actual.data, jnp.asarray([expected_data]))


@pytest.mark.parametrize(
    ("inf", "sup", "expected"),
    [
        (0.100, 0.120, 0.0),
        (0.100, 0.125, 0.0),
        (0.125, 0.200, 2.5),
        (0.125, 0.130, 2.5),
        (0.249, 0.251, -1.25),
    ],
)
def test_log_signature_of_short_interval_uses_contained_endpoint(
    inf,
    sup,
    expected,
):
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((16, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[1, 0].set(2.5)
    cache = cache.at[2, 0].set(-1.25)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=3,
    )

    result = stream.log_signature(RealInterval(inf, sup, IntervalType.ClOpen))

    assert jnp.allclose(result.data, jnp.asarray([expected], dtype=jnp.float32))


@pytest.mark.parametrize(
    ("query", "expect_cache_gradient"),
    [
        (RealInterval(0.5, 0.5, IntervalType.ClOpen), False),
        (RealInterval(0.125, 0.875, IntervalType.ClOpen), True),
    ],
)
def test_zero_cache_sentinel_does_not_receive_cotangents(query, expect_cache_gradient):
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.asarray(
        [[1.0], [2.0], [3.0], [4.0], [3.0], [7.0], [10.0], [0.0]],
        dtype=jnp.float32,
    )

    def objective(cache_data):
        stream = LieIncrementStream(cache_data, lie_basis, resolution=2)
        return jnp.sum(stream.log_signature(query).data)

    gradient = jax.jit(jax.grad(objective))(cache)

    assert jnp.all(gradient[-1] == 0.0)
    assert bool(jnp.any(gradient[:-1] != 0.0)) is expect_cache_gradient


def test_opencl_query_excludes_aligned_clopen_cache_endpoint():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((16, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[2, 0].set(2.5)
    cache = cache.at[3, 0].set(-1.25)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=3,
    )

    result = stream.log_signature(RealInterval(0.25, 0.5, IntervalType.OpenCl))

    assert jnp.allclose(result.data, jnp.asarray([-1.25], dtype=jnp.float32))


def test_opencl_query_does_not_nudge_unaligned_endpoint():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((16, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[2, 0].set(2.5)
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=3,
    )

    result = stream.log_signature(RealInterval(0.249, 0.251, IntervalType.OpenCl))

    assert jnp.allclose(result.data, jnp.asarray([2.5], dtype=jnp.float32))


def test_batched_opencl_queries_match_inward_nudged_clopen_queries():
    lie_basis = LieBasis(width=1, depth=1)
    cache = jnp.zeros((16, lie_basis.size()), dtype=jnp.float32)
    cache = cache.at[:8, 0].set(jnp.arange(1, 9, dtype=jnp.float32))
    stream = LieIncrementStream(
        cache,
        lie_basis,
        support=RealInterval(0.0, 1.0, IntervalType.ClOpen),
        resolution=3,
    )

    opencl = stream.log_signature(
        RealInterval(
            jnp.asarray([0.25, 0.20, 0.50]),
            jnp.asarray([0.75, 0.60, 0.55]),
            IntervalType.OpenCl,
        )
    )
    nudged_clopen = stream.log_signature(
        RealInterval(
            jnp.asarray([0.375, 0.20, 0.625]),
            jnp.asarray([0.75, 0.60, 0.55]),
            IntervalType.ClOpen,
        )
    )

    assert jnp.allclose(opencl.data, nudged_clopen.data)


def _build_l_shape_stream(t0, t1, increments):
    """Build a width-2 depth-2 LieIncrementStream from a 2D increment path.

    Timestamps are a linspace over ``[t0, t1]`` with a trailing zero increment.
    """
    lie_basis = LieBasis(width=2, depth=2)
    rows = [*list(increments), [0.0, 0.0]]
    ts = jnp.linspace(t0, t1, len(rows), dtype=jnp.float64)
    data = jnp.asarray(rows, dtype=jnp.float64)
    return LieIncrementStream.from_increments(
        timestamps=ts,
        data=data,
        resolution=3,
        input_data_basis=None,
        lie_basis=lie_basis,
        interval_type=IntervalType.ClOpen,
        time_dtype=jnp.float64.dtype,
    )


def test_from_increments_automatic_resolution_preserves_increment_total():
    lie_basis = LieBasis(width=1, depth=1)
    timestamps = jnp.array([1.0, 0.0, 0.75, 0.25, 0.5], dtype=jnp.float32)
    data = jnp.array([[5.0], [1.0], [4.0], [2.0], [3.0]], dtype=jnp.float32)

    with pytest.warns(DeprecationWarning, match="Automatic resolution selection"):
        stream = LieIncrementStream.from_increments(
            timestamps=timestamps,
            data=data,
            resolution=None,
            input_data_basis=None,
            lie_basis=lie_basis,
        )

    assert stream.batch_dims == ()
    assert stream.resolution == compute_separating_resolution([timestamps])
    assert jnp.allclose(
        stream.log_signature(stream.support).data,
        jnp.sum(data, axis=0),
    )


def test_from_increments_recovers_analytic_levy_area_on_nonunit_support():
    """Timestamps must be normalised onto the unit interval before bucketing.

    For an L-shaped path the width-2 depth-2 log-signature is
    ``[dx, dy, area]`` with signed Levy area +/-1/2.
    """
    right_then_up = _build_l_shape_stream(0.0, 2.0, [[1.0, 0.0], [0.0, 1.0]])
    up_then_right = _build_l_shape_stream(0.0, 2.0, [[0.0, 1.0], [1.0, 0.0]])

    rt = right_then_up.log_signature(right_then_up.support).data
    ur = up_then_right.log_signature(up_then_right.support).data

    assert jnp.allclose(rt, jnp.array([1.0, 1.0, 0.5]), atol=1e-6)
    assert jnp.allclose(ur, jnp.array([1.0, 1.0, -0.5]), atol=1e-6)
    # Order sensitivity: swapping the two increments flips the Levy area sign.
    assert not jnp.allclose(rt, ur, atol=1e-6)


def test_from_increments_subinterval_satisfies_chen_identity():
    lie_basis = LieBasis(width=2, depth=2)
    timestamps = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float32)
    data = jnp.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [0.0, -0.25],
            [-0.5, 0.0],
            [0.0, 0.75],
            [0.25, 0.0],
            [0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=4,
        input_data_basis=None,
        lie_basis=lie_basis,
    )
    support_length = stream.support.sup - stream.support.inf

    inf = stream.support.inf + 0.13 * support_length
    split = stream.support.inf + 0.53 * support_length
    sup = stream.support.inf + 0.89 * support_length
    whole = stream.log_signature(RealInterval(inf, sup, IntervalType.ClOpen))
    left = stream.log_signature(RealInterval(inf, split, IntervalType.ClOpen))
    right = stream.log_signature(RealInterval(split, sup, IntervalType.ClOpen))

    combined = rpj.cbh(left, right, lie_basis=lie_basis)

    assert jnp.allclose(whole.data, combined.data, atol=1e-6)


@pytest.mark.parametrize(
    ("origin", "scale", "time_dtype"),
    [
        pytest.param(0.0, 1.0, jnp.float32, id="short-span"),
        pytest.param(0.0, 1000.0, jnp.float32, id="milliseconds"),
        pytest.param(1_700_000_000.0, 1.0, jnp.float64, id="unix-short-span"),
        # These observations remain distinct even at float32 Unix precision.
        pytest.param(1_700_000_000.0, 204_800.0, jnp.float32, id="unix-float32"),
    ],
)
def test_from_increments_support_padding_preserves_bucket_selection(
    origin, scale, time_dtype
):
    timestamps = jnp.asarray(
        [origin + scale * offset for offset in (0.0, 0.005, 0.01)],
        dtype=time_dtype,
    )
    increments = jnp.array([[1.0], [2.0], [4.0]], dtype=jnp.float32)
    lie_basis = LieBasis(width=1, depth=1)
    stream = LieIncrementStream.from_increments(
        timestamps,
        increments,
        resolution=3,
        input_data_basis=lie_basis,
        lie_basis=lie_basis,
        time_dtype=time_dtype,
    )

    assert stream.support.sup > timestamps[-1]
    assert jnp.array_equal(stream.log_signature().data, increments.sum(axis=0))

    cuts = jnp.asarray(
        [origin + scale * offset for offset in (0.004, 0.008)], dtype=time_dtype
    )
    edges = jnp.concatenate((timestamps[:1], cuts, stream.support.sup[None]))
    intervals = RealInterval(edges[:-1], edges[1:], IntervalType.ClOpen)
    assert jnp.array_equal(stream.log_signature(intervals).data, increments)


@pytest.mark.parametrize(
    ("timestamps", "split", "expected"),
    [
        # Support [0, 17/16) at resolution 4, so 0.5 maps to 7.53 cells and
        # the query [0, 0.5) rounds to cells [0, 8).
        (
            (jnp.arange(8) / 8).at[-1].set(1.0),
            (0.0, 0.5, 1.0),
            (0b00011111, 0b11100000),
        ),
        # Support [0, 9/8) at resolution 3, so 0.5 maps to 3.56 cells.
        (
            jnp.linspace(0.0, 0.9, 8).at[-1].set(1.0),
            (0.0, 0.5, 1.0),
            (0b00011111, 0b11100000),
        ),
        # Support [0, 63/128) at resolution 3, so 0.24 maps to 3.90 cells.
        (jnp.arange(8) / 16, (0.0, 0.24, 0.5), (0b00001111, 0b11110000)),
    ],
)
def test_from_increments_split_at_offgrid_point_keeps_all_cells(
    timestamps, split, expected
):
    """Queries whose cell count rounds up to a power of two keep every cell.

    Increment ``k`` has first coordinate ``2**k``, so level 1 of the log
    signature is a bitmask of the increments a query includes. An endpoint
    inside a cell snaps to the next cell boundary, so the left query also
    includes the increment in the cell that straddles the split point.
    """
    lie_basis = LieBasis(width=2, depth=2)
    num_increments = timestamps.shape[0]
    data = jnp.zeros((num_increments, 2)).at[:, 0].set(2.0 ** jnp.arange(8))
    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=compute_separating_resolution([timestamps]),
        input_data_basis=None,
        lie_basis=lie_basis,
    )

    def level1(inf, sup):
        interval = RealInterval(inf, sup, IntervalType.ClOpen)
        return round(float(stream.log_signature(interval).data[0]))

    inf, mid, sup = split
    expected_left, expected_right = expected

    assert level1(inf, mid) == expected_left
    assert level1(mid, sup) == expected_right
    assert level1(inf, sup) == expected_left + expected_right


def test_from_increments_is_invariant_to_timestamp_rescaling():
    """The signature depends on increment order, not the timestamp scale/offset.

    Building the same L-path over ``[0, 1]``, ``[0, 2]`` and an offset span
    ``[5, 9]`` must give an identical log-signature.
    """
    reference = _build_l_shape_stream(0.0, 1.0, [[1.0, 0.0], [0.0, 1.0]])
    ref_data = reference.log_signature(reference.support).data

    for t0, t1 in [(0.0, 2.0), (5.0, 9.0), (-3.0, -1.0)]:
        stream = _build_l_shape_stream(t0, t1, [[1.0, 0.0], [0.0, 1.0]])
        data = stream.log_signature(stream.support).data
        assert jnp.allclose(data, ref_data, atol=1e-6)


def test_from_increments_accepts_traced_data():
    timestamps = jnp.asarray([0.1, 0.3, 0.6], dtype=jnp.float32)
    data = jnp.asarray([[0.2], [0.3], [0.4]], dtype=jnp.float32)
    lie_basis = LieBasis(width=1, depth=1)

    @jax.jit
    def build_cache(data_arg):
        stream = LieIncrementStream.from_increments(
            timestamps,
            data_arg,
            resolution=2,
            input_data_basis=lie_basis,
            lie_basis=lie_basis,
        )
        return stream._cache

    cache = build_cache(data)

    assert cache.shape == (8, lie_basis.size())


def test_from_increments_timestamps_are_not_differentiable():
    timestamps = jnp.asarray([0.1, 0.3, 0.6], dtype=jnp.float32)
    data = jnp.asarray([[0.2], [0.3], [0.4]], dtype=jnp.float32)
    lie_basis = LieBasis(width=1, depth=1)

    def objective(timestamp_arg):
        stream = LieIncrementStream.from_increments(
            timestamp_arg,
            data,
            resolution=2,
            input_data_basis=lie_basis,
            lie_basis=lie_basis,
        )
        return jnp.sum(stream._cache)

    gradient = jax.jit(jax.grad(objective))(timestamps)

    assert jnp.all(gradient == 0.0)


def test_from_increments_accepts_multiple_traced_timestamp_arrays():
    timestamps = [
        jnp.asarray([0.1, 0.4], dtype=jnp.float32),
        jnp.asarray([0.2, 0.7], dtype=jnp.float32),
    ]
    data = [
        jnp.asarray([[0.2], [0.3]], dtype=jnp.float32),
        jnp.asarray([[0.4], [0.5]], dtype=jnp.float32),
    ]
    lie_basis = LieBasis(width=1, depth=1)

    @jax.jit
    def build_cache_and_support(ts0, ts1, data0, data1):
        stream = LieIncrementStream.from_increments(
            [ts0, ts1],
            [data0, data1],
            resolution=2,
            input_data_basis=lie_basis,
            lie_basis=lie_basis,
        )
        return stream._cache, stream.support.inf, stream.support.sup

    cache, support_inf, support_sup = build_cache_and_support(
        timestamps[0], timestamps[1], data[0], data[1]
    )

    assert cache.shape == (8, 2, lie_basis.size())
    assert support_inf.shape == ()
    assert support_sup.shape == ()
    assert support_inf == jnp.min(jnp.stack(timestamps))
    assert support_sup > jnp.max(jnp.stack(timestamps))


def test_from_increments_supports_multiple_batched_input_streams():
    timestamps = [
        jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32),
        jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32),
    ]
    data = [
        jnp.array([[1.0], [2.0], [3.0]], dtype=jnp.float32),
        jnp.array([[-1.0], [0.5], [2.0]], dtype=jnp.float32),
    ]
    basis = LieBasis(width=1, depth=2)

    batched = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=3,
        input_data_basis=None,
        lie_basis=basis,
    )

    assert batched.batch_dims == (2,)
    actual = batched.log_signature(batched.support).data
    for i in range(2):
        single = LieIncrementStream.from_increments(
            timestamps=timestamps[i],
            data=data[i],
            resolution=3,
            input_data_basis=None,
            lie_basis=basis,
        )
        assert jnp.allclose(actual[i], single.log_signature(single.support).data)


def test_from_increments_preserves_batch_dims_of_single_data_array():
    timestamps = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    data = jnp.arange(18, dtype=jnp.float32).reshape(3, 2, 3, 1)
    basis = LieBasis(width=1, depth=1)

    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=2,
        input_data_basis=None,
        lie_basis=basis,
    )

    assert stream.batch_dims == (2, 3)
    assert stream.log_signature(stream.support).data.shape == (2, 3, basis.size())
    assert jnp.allclose(
        stream.log_signature(stream.support).data,
        data.sum(axis=0),
    )


def test_from_increments_preserves_leading_unit_data_batch_dimension():
    timestamps = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    data = jnp.arange(6, dtype=jnp.float32).reshape(3, 1, 2, 1)
    basis = LieBasis(width=1, depth=1)

    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=2,
        input_data_basis=None,
        lie_basis=basis,
    )

    assert stream.batch_dims == (1, 2)
    assert stream.log_signature(stream.support).data.shape == (1, 2, basis.size())
    assert jnp.allclose(
        stream.log_signature(stream.support).data,
        data.sum(axis=0),
    )


def test_from_increments_sorts_each_input_by_timestamp():
    basis = LieBasis(width=2, depth=2)
    # The first two timestamps deliberately occupy the same finest-level
    # bucket. A stable sort by bucket alone would preserve the shuffled input
    # order and reverse these noncommuting increments.
    ordered_timestamps = jnp.array([0.0, 0.1, 1.0], dtype=jnp.float32)
    ordered_data = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    shuffled_timestamps = jnp.array([0.1, 0.0, 1.0], dtype=jnp.float32)
    shuffled_data = jnp.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)

    ordered = LieIncrementStream.from_increments(
        timestamps=ordered_timestamps,
        data=ordered_data,
        resolution=1,
        input_data_basis=None,
        lie_basis=basis,
    )
    shuffled = LieIncrementStream.from_increments(
        timestamps=shuffled_timestamps,
        data=shuffled_data,
        resolution=1,
        input_data_basis=None,
        lie_basis=basis,
    )

    assert jnp.allclose(
        shuffled.log_signature(shuffled.support).data,
        ordered.log_signature(ordered.support).data,
        atol=1e-6,
    )


def test_from_increments_preserves_order_for_increments_in_one_bucket():
    basis = LieBasis(width=2, depth=2)
    timestamps = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    data = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)

    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=1,
        input_data_basis=None,
        lie_basis=basis,
    )

    expected = rpj.cbh(
        rpj.Lie(jnp.array([1.0, 0.0], dtype=jnp.float32), LieBasis(width=2, depth=1)),
        rpj.Lie(jnp.array([0.0, 1.0], dtype=jnp.float32), LieBasis(width=2, depth=1)),
        lie_basis=basis,
    )
    expected = rpj.cbh(
        expected,
        rpj.Lie.zero(basis),
        lie_basis=basis,
    )

    assert jnp.allclose(
        stream.log_signature(stream.support).data,
        expected.data,
        atol=1e-6,
    )


def test_from_increments_pads_data_to_the_input_basis():
    input_basis = LieBasis(width=2, depth=1)
    output_basis = LieBasis(width=2, depth=2)
    timestamps = jnp.array([0.0, 1.0], dtype=jnp.float32)
    data = jnp.array([[0.25, -0.5], [0.0, 0.0]], dtype=jnp.float32)

    stream = LieIncrementStream.from_increments(
        timestamps=timestamps,
        data=data,
        resolution=2,
        input_data_basis=input_basis,
        lie_basis=output_basis,
    )

    expected = rpj.Lie(data[0], input_basis).change_depth(output_basis.depth)
    assert stream.lie_basis == output_basis
    assert jnp.allclose(
        stream.log_signature(stream.support).data,
        expected.data,
        atol=1e-6,
    )


def test_from_increments_rejects_opencl_cache():
    with pytest.raises(ValueError, match="only supports ClOpen dyadic caches"):
        LieIncrementStream.from_increments(
            timestamps=jnp.array([0.0, 1.0], dtype=jnp.float32),
            data=jnp.array([[1.0], [0.0]], dtype=jnp.float32),
            resolution=1,
            input_data_basis=None,
            lie_basis=LieBasis(width=1, depth=1),
            interval_type=IntervalType.OpenCl,
        )


@pytest.mark.parametrize(
    ("timestamps", "data", "match"),
    [
        (
            jnp.array([0.0, 1.0], dtype=jnp.float32),
            jnp.array([[1.0]], dtype=jnp.float32),
            "time dimension mismatch",
        ),
        (
            jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            jnp.array([[1.0], [2.0]], dtype=jnp.float32),
            "timestamps must be held in 1D arrays",
        ),
        (
            [jnp.array([0.0, 1.0], dtype=jnp.float32)],
            [
                jnp.array([[1.0], [2.0]], dtype=jnp.float32),
                jnp.array([[3.0], [4.0]], dtype=jnp.float32),
            ],
            "same length",
        ),
    ],
)
def test_from_increments_rejects_invalid_shapes(timestamps, data, match):
    with pytest.raises(ValueError, match=match):
        LieIncrementStream.from_increments(
            timestamps=timestamps,
            data=data,
            resolution=2,
            input_data_basis=None,
            lie_basis=LieBasis(width=1, depth=2),
        )


@pytest.mark.parametrize(
    ("timestamps", "data", "empty_index"),
    [
        (
            jnp.empty((0,), dtype=jnp.float32),
            jnp.empty((0, 1), dtype=jnp.float32),
            0,
        ),
        (
            [
                jnp.array([0.0, 1.0], dtype=jnp.float32),
                jnp.empty((0,), dtype=jnp.float32),
            ],
            [
                jnp.array([[1.0], [2.0]], dtype=jnp.float32),
                jnp.empty((0, 1), dtype=jnp.float32),
            ],
            1,
        ),
    ],
)
def test_from_increments_rejects_empty_timestamp_arrays(timestamps, data, empty_index):
    with pytest.raises(
        ValueError, match=rf"timestamp array at index {empty_index} must not be empty"
    ):
        LieIncrementStream.from_increments(
            timestamps=timestamps,
            data=data,
            resolution=2,
            input_data_basis=None,
            lie_basis=LieBasis(width=1, depth=2),
        )


def test_from_increments_rejects_inconsistent_batch_dimensions():
    timestamps = [
        jnp.array([0.0, 1.0], dtype=jnp.float32),
        jnp.array([0.0, 1.0], dtype=jnp.float32),
    ]
    data = [
        jnp.ones((2, 1), dtype=jnp.float32),
        jnp.ones((2, 2, 1), dtype=jnp.float32),
    ]

    with pytest.raises(ValueError, match="Batch dimension mismatch at index 1"):
        LieIncrementStream.from_increments(
            timestamps=timestamps,
            data=data,
            resolution=2,
            input_data_basis=None,
            lie_basis=LieBasis(width=1, depth=2),
        )
