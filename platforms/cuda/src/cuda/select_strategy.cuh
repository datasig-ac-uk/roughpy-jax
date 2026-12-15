#ifndef ROUGHPY_JAX_CUDA_SELECT_STRATEGY_CUH
#define ROUGHPY_JAX_CUDA_SELECT_STRATEGY_CUH

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include <rpp/architecture.hpp>
#include <rpp/gpu/architecture.hpp>
#include <rpp/gpu/block/strategy.hpp>

#include <xla_helpers/xla_common.hpp>

namespace rpy::jax::cuda {
using DefaultArch = rpp::gpu::arch::DefaultArchitecture;

namespace detail {


inline constexpr int32_t cuda_grid_max = std::numeric_limits<int32_t>::max();


template <typename Strategy, typename F>
xla::ffi::Error
launch(Strategy&& strategy, int64_t n_objects, F&& func) noexcept {
    using Index = typename Strategy::Index;
    constexpr int64_t max_batch_size =
        std::min<int64_t>(cuda_grid_max, std::numeric_limits<Index>::max()) -
        strategy.objects_per_block();

    for (int64_t batch_start = 0; batch_start < n_objects;
         batch_start += max_batch_size) {
        const auto batch_size =
            std::min(n_objects - batch_start, max_batch_size);

        auto err = func(strategy, batch_start, static_cast<Index>(batch_size));
        if (!err) {
            return map_err(std::move(err));
        }
    }

    return xla::ffi::Error::Success();
}
} // namespace detail

template <typename Accum,
          typename Arch = DefaultArch,
          typename Index,
          typename F>
xla::ffi::Error
select_strategy(Index problem_size, int64_t n_objects, F&& func) noexcept {
    if (problem_size < 64) {
        using Strategy =
            rpp::gpu::strategies::BlockStrategy<Accum, 32, 256, Arch>;
        return detail::launch(Strategy{32}, n_objects, std::forward<F>(func));
    }
    if (problem_size < 128) {
        using Strategy =
            rpp::gpu::strategies::BlockStrategy<Accum, 64, 256, Arch>;
        return detail::launch(Strategy{64}, n_objects, std::forward<F>(func));
    }
    if (problem_size < 256) {
        using Strategy =
            rpp::gpu::strategies::BlockStrategy<Accum, 128, 256, Arch>;
        return detail::launch(Strategy{128}, n_objects, std::forward<F>(func));
    }
    using Strategy = rpp::gpu::strategies::BlockStrategy<Accum, 256, 256, Arch>;
    return detail::launch(Strategy{256}, n_objects, std::forward<F>(func));
}
} // namespace rpy::jax::cuda


#endif // ROUGHPY_JAX_CUDA_SELECT_STRATEGY_CUH
