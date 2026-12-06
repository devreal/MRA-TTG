#ifndef MRA_KERNELS_NORM_H
#define MRA_KERNELS_NORM_H

#include <array>
#include <tuple>

#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/misc/device_batch_pool.h"
#include "mra/ops/functions.h"
#include "mra/tensor/tensorview.h"

namespace mra {
  namespace detail {
    /**
     * Squared norm of function pos at this node (zero where the function is zero
     * here). Executed by one block; shared by norm_kernel and norm_kernel_batched.
     * The squared norms are summed up the tree by the host-side reduction in
     * mra/tasks/norm.h, which takes the square root at the root.
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void norm_process_one(
      const concepts::TensorView<NDIM+1> auto& node,
      T* result_norms,
      size_type pos)
    {
      SHARED DenseTensorView<const T, NDIM> n;
      SHARED bool is_zero;
      SHARED T node_normsq;
      if (is_team_lead()) {
        is_zero = node.is_zero(pos);
        if (!is_zero) n = node(pos);
      }
      SYNCTHREADS();
      if (is_zero) {
        if (is_team_lead()) result_norms[pos] = T(0);
      } else {
        sumabssq(n, &node_normsq);
        /* wait for all threads to contribute */
        SYNCTHREADS();
        if (is_team_lead()) result_norms[pos] = node_normsq;
      }
      SYNCTHREADS(); // shared state is rewritten by the next call
    }

    template <typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void norm_kernel(
      const concepts::TensorView<NDIM+1> auto node,
      T* result_norms,
      size_type N,
      size_type K)
    {
      // One block per function, including functions that are zero at this node,
      // so that every entry of result_norms is written.
      for (size_type pos = blockIdx.x; pos < N; pos += gridDim.x) {
        norm_process_one<T, NDIM>(node, result_norms, pos);
      }
    }
  } // namespace detail


  template <typename T, Dimension NDIM>
  void submit_norm_kernel(
    const Key<NDIM>& key,
    size_type N,
    size_type K,
    const concepts::TensorView<NDIM+1> auto& in,
    concepts::TensorView<1> auto& result_norms,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    Dim3 thread_dims = max_thread_dims(2*K);

    CALL_KERNEL((detail::norm_kernel<T, NDIM>), N, thread_dims, 0, stream,
        (in, result_norms.data(), N, K));
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the norm kernel, used by ttg::device::coop()/
   * TT::set_batch_matcher() in mra/tasks/norm.h. There is no operator data, so
   * batching is unrestricted. The norms are dense and written in full, so no sparsity
   * needs to be pushed. The combined launch has one block per function of every
   * member, as the unbatched kernel.
   */
  namespace detail {

    template <typename T, Dimension NDIM>
    using NormBatchArg = std::tuple<
      SparseTensorView<T, NDIM+1>,   // node
      T*                             // result norms
    >;

    /// the functions a block of norm_kernel_batched handles at a time
    inline constexpr unsigned norm_batched_chunk = 64;

    /**
     * One warp per function of every member: the member is looked up by the warp
     * (find_member_for_pos_warp), the lanes sum the squares of the function's coefficients
     * and reduce them in the warp. A block handles norm_batched_chunk consecutive functions
     * and writes their norms together: with results through the batch slot they go to
     * mapped host memory, where a separate 8-byte store per function costs a PCIe
     * transaction each (~150 ns per function, whatever the kernel does otherwise), while
     * the norms of consecutive functions of a member are adjacent there.
     */
    template <typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void norm_kernel_batched(
      NormBatchArg<T, NDIM>* args,      // device ptr, size == num_members
      const size_type* member_offsets,  // device ptr, size == num_members+1
      size_type num_members,
      size_type total,                  // the functions of all members
      size_type K)
    {
#ifdef HAVE_DEVICE_ARCH
      SHARED T sums[norm_batched_chunk];
      SHARED T* dsts[norm_batched_chunk];
      const unsigned lane = thread_id() % MRA_WARP_SIZE;
      const size_type warps = block_size() / MRA_WARP_SIZE;
      const size_type warp = thread_id() / MRA_WARP_SIZE;
      for (size_type base = blockIdx.x*size_type(norm_batched_chunk); base < total;
           base += size_type(gridDim.x)*norm_batched_chunk) {
        /* uniform in the warp: every lane takes every branch below that the warp takes */
        for (size_type i = warp; i < norm_batched_chunk && base + i < total; i += warps) {
          const size_type pos = base + i;
          size_type local;
          const size_type m = find_member_for_pos_warp(member_offsets, num_members, pos, &local);
          const auto& node = std::get<0>(args[m]); // const: the view is empty where the function is zero
          const auto f = view_at_warp(node, local);
          T sum = T(0);
          if (f.data() != nullptr) {
            const T* p = f.data();
            const size_type n = f.size();
            for (size_type e = lane; e < n; e += MRA_WARP_SIZE) {
              const auto a = std::abs(p[e]);
              sum += a*a;
            }
            sum = reduce_warp(sum, lane, MRA_WARP_SIZE);
          }
          if (lane == 0) {
            sums[i] = sum;
            dsts[i] = &std::get<1>(args[m])[local];
          }
        }
        SYNCTHREADS();
        if (thread_id() < norm_batched_chunk && base + thread_id() < total) *dsts[thread_id()] = sums[thread_id()];
        SYNCTHREADS(); // sums/dsts of the next chunk
      }
#endif // HAVE_DEVICE_ARCH
    }

    /// launches norm_kernel_batched on the marshalled batch (see submit_norm_batch_leader)
    template <typename T, Dimension NDIM>
    void launch_norm_kernel_batched(
      NormBatchArg<T, NDIM>* args,
      const size_type* member_offsets,
      size_type num_members,
      size_type total,
      size_type K,
      ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      /* 8 warps of 32 lanes (4 of 64), norm_batched_chunk functions per block */
      constexpr unsigned threads = 256;
      const size_type blocks = (total + norm_batched_chunk - 1) / norm_batched_chunk;
      CALL_KERNEL((norm_kernel_batched<T, NDIM>), blocks, threads, 0, stream,
                  (args, member_offsets, num_members, total, K));
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

    /**
     * Called by every member of a batch with the batch_view returned by its
     * `co_await ttg::device::coop<Key<NDIM>>(node_view, result, N)`;
     * the leader marshals every member and submits one combined launch.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_norm_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<NormBatchArg<T, NDIM>>& registry,
      size_type K,
      const char* label = "norm") /* the NVTX range of the launch */
    {
      using arg_t = NormBatchArg<T, NDIM>;
      if (!batch.is_leader()) return;
      BatchRange batch_range(label, batch.size());

      const std::size_t nb = batch.size();
      size_type total_blocks = 0;
      for (std::size_t m = 0; m < nb; ++m) total_blocks += batch[m].template get<2>();
      if (total_blocks == 0) return;

      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      const std::size_t max_batch = registry.get_max_batch_size();
      auto& slot = pool.acquire(max_batch, max_batch + 1, /*num_sparsity=*/0);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      /* with results_via_slot(), the members pass the host memory their norms go to, and the
       * kernel writes them into the slot (see GroupedBatchPool::add_result) */
      const bool slot_results = results_via_slot();
      if (slot_results) {
        std::size_t result_bytes = 0;
        for (std::size_t m = 0; m < nb; ++m) result_bytes += (batch[m].template get<2>() * sizeof(T) + 15) / 16 * 16;
        pool.begin_results(slot, result_bytes);
      }
      for (std::size_t m = 0; m < nb; ++m) {
        auto& b = batch[m];
        T* result = b.template get<1>();
        if (slot_results) result = pool.template add_result<T>(slot, result, b.template get<2>(), true);
        slot.args.emplace_back(b.template get<0>(), result);
        slot.offsets[m + 1] = slot.offsets[m] + b.template get<2>();
      }

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, nb, slot.offsets.size(), pool.device_id, stream);
      launch_norm_kernel_batched<T, NDIM>(slot.dev_args, slot.dev_offsets, static_cast<size_type>(nb),
                                          total_blocks, K, stream);
      pool.mark_submitted(slot, stream);
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

} // namespace mra

#endif // MRA_KERNELS_NORM_H
