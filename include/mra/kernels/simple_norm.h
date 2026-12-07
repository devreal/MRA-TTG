#ifndef MRA_KERNELS_SIMPLE_NORM_H
#define MRA_KERNELS_SIMPLE_NORM_H

#include <tuple>

#include "mra/misc/platform.h"
#include "mra/misc/types.h"
#include "mra/misc/key.h"
#include "mra/misc/device_batch_pool.h"
#include "mra/kernels/norm.h"
#include "mra/ops/functions.h"
#include "mra/tensor/tensorview.h"

namespace mra {
  namespace detail {

    /**
     * Processes one function of one node: computes its norm, or writes 0 for
     * a zero function -- the per-block body shared by both the unbatched
     * simple_norm_kernel below and simple_norm_kernel_batched further down,
     * so there is exactly one copy of this logic to maintain.
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void simple_norm_process_one(
      const concepts::TensorView<NDIM+1> auto& node,
      concepts::TensorView<1> auto& result_norms,
      size_type pos)
    {
      SHARED DenseTensorView<const T, NDIM> n;
      if (node.is_zero(pos)) {
        if (is_team_lead()) {
          result_norms[pos] = T(0);
        }
        return; // skip zero-function entries
      }
      if (is_team_lead()) {
        n = node(pos);
      }
      SYNCTHREADS();
      T norm = normf(n);
      if (is_team_lead()) {
        result_norms[pos] = norm;
      }
    }

    template <Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void simple_norm_kernel(
      Key<NDIM> key,
      const concepts::TensorView<NDIM+1> auto node,
      concepts::TensorView<1> auto result_norms,
      size_type N)
    {
      using T = typename std::remove_reference_t<decltype(node)>::value_type;
      for (size_type pos = blockIdx.x; pos < N; pos += gridDim.x) {
        simple_norm_process_one<T, NDIM>(node, result_norms, pos);
      }
    }
  } // namespace detail


  template <Dimension NDIM>
  void submit_simple_norm_kernel(
    Key<NDIM> key,
    const concepts::TensorView<NDIM+1> auto&& in,
    size_type N,
    concepts::TensorView<1> auto&& result_norms)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    /* simple norm calculation can use as many threads as are available */
    CALL_KERNEL(detail::simple_norm_kernel, N, MAX_THREADS_PER_BLOCK, 0, ttg::device::current_stream(),
        (key, in, result_norms, N));
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the simple_norm kernel, used by ttg::device::coop()/
   * TT::set_batch_matcher() in mra/tasks/convolution.h. Unlike compress,
   * simple_norm has no shared operator data at all -- every per-member
   * argument is just its own node/result views and its own function count N.
   * Batching is therefore fully unrestricted (any two members may batch,
   * regardless of level or position). The combined launch is norm.h's
   * norm_kernel_batched (taking square roots), over the non-zero functions of
   * the members only: each member passes its node's count of them
   * (coop(node_view, result_view, N, n_nonzero)), and the norms of the zero
   * functions are zeroed before the launch.
   */
  namespace detail {

    template <typename T, Dimension NDIM>
    using SimpleNormBatchArg = std::tuple<
      SparseTensorView<T, NDIM+1>, // node
      DenseTensorView<T, 1>,       // result_norms
      size_type                    // N: this member's own function count
    >;

    /* Named indices into SimpleNormBatchArg, so callers don't sprinkle magic
     * std::get<N> numbers across the kernel, submit function, and marshaling loop. */
    struct SimpleNormBatchArgIdx {
      static constexpr std::size_t node         = 0;
      static constexpr std::size_t result_norms = 1;
      static constexpr std::size_t n            = 2;
    };

  } // namespace detail

  /**
   * Batched counterpart of submit_simple_norm_kernel: launches one kernel on
   * behalf of every member already marshaled into slot.args (by the caller,
   * via detail::submit_simple_norm_batch_leader below).
   */
  template <typename T, Dimension NDIM>
  void submit_simple_norm_kernel_batched(
    detail::GroupedBatchPool<detail::SimpleNormBatchArg<T, NDIM>>& pool,
    typename detail::GroupedBatchPool<detail::SimpleNormBatchArg<T, NDIM>>::slot_t& slot,
    size_type total_blocks,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    using arg_t = detail::SimpleNormBatchArg<T, NDIM>;
    const size_type num_members = static_cast<size_type>(slot.args.size());

    // Single combined H2D transfer for args/offsets -- no extra per-member
    // copies needed (unlike compress's sparsity staging): result_norms is a
    // plain dense buffer, fully covered by this member's own N blocks, and
    // node's sparsity already lives on the device from whatever produced it.
    detail::submit_grouped_copy<arg_t>(slot, num_members, slot.offsets.size(), pool.device_id, stream);

    /* the norms (square roots) of the members' non-zero functions, see norm_kernel_batched */
    detail::launch_nonzero_norms<T, NDIM, arg_t, true>(slot.dev_args, slot.dev_offsets, num_members,
                                                       total_blocks, stream);

    pool.mark_submitted(slot, stream);
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /**
     * Shared by convolution.h's norm_tt: given the batch_view returned by
     * its own `co_await ttg::device::coop<Key<NDIM>>(...)` (which must stay
     * inline in the coroutine -- only the ordinary, non-suspending code
     * below is worth sharing), marshal every member into the current
     * device's pool and submit one combined kernel launch if this task is
     * the batch's leader.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_simple_norm_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<SimpleNormBatchArg<T, NDIM>>& registry)
    {
      if (!batch.is_leader()) return;
      BatchRange batch_range("simple_norm", batch.size());

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      auto& slot = pool.acquire(registry.get_max_batch_size(), registry.get_max_batch_size() + 1, /*num_sparsity=*/0);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();

      /* with results_via_slot(), the members' result views are host memory: the kernel writes
       * into the slot instead (see GroupedBatchPool::add_result and make_convolution) */
      const bool slot_results = results_via_slot();
      if (slot_results) {
        std::size_t result_bytes = 0;
        for (std::size_t m = 0; m < nb; ++m) result_bytes += (batch[m].template get<2>() * sizeof(T) + 15) / 16 * 16;
        pool.begin_results(slot, result_bytes);
      }
      for (std::size_t m = 0; m < nb; ++m) {
        auto& m_node         = batch[m].template get<0>();
        auto& m_result_norms = batch[m].template get<1>();
        const size_type m_N  = batch[m].template get<2>();
        const size_type m_nz = batch[m].template get<3>();

        if (slot_results) {
          std::remove_reference_t<decltype(m_result_norms)> slot_norms(
            pool.template add_result<T>(slot, m_result_norms.data(), m_N, true), m_N); // zeroed here
          slot.args.emplace_back(m_node, slot_norms, m_N);
        } else {
          /* the kernel writes only the non-zero functions: the grouped copy zeroes the rest */
          if (m_N > 0) {
            slot.extra_dsts.push_back(m_result_norms.data());
            slot.extra_srcs.push_back(nullptr);
            slot.extra_sizes.push_back(m_N * sizeof(T));
          }
          slot.args.emplace_back(m_node, m_result_norms, m_N);
        }
        slot.offsets[m + 1] = slot.offsets[m] + m_nz;
      }
      const size_type total_blocks = slot.offsets[nb];
      submit_simple_norm_kernel_batched<T, NDIM>(pool, slot, total_blocks, ttg::device::current_stream());
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

} // namespace mra

#endif // MRA_KERNELS_SIMPLE_NORM_H
