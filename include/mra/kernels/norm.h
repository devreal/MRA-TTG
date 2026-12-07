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
   * batching is unrestricted. The combined launch covers only the non-zero functions of
   * the members: the members' norms are zeroed before the launch (on the host for results
   * through the batch slot, by the grouped copy otherwise) and the kernel writes the
   * non-zero ones.
   */
  namespace detail {

    template <typename T, Dimension NDIM>
    using NormBatchArg = std::tuple<
      SparseTensorView<T, NDIM+1>,   // node
      T*,                            // result norms (N values)
      size_type                      // N: the node's functions
    >;

    /// the most functions a block of norm_kernel_batched handles at a time
    inline constexpr unsigned norm_batched_chunk = 64;
    /// the fewest: one per warp of its 256 threads
    inline constexpr unsigned norm_batched_min_chunk = 8;
    /// the blocks launch_nonzero_norms aims for, so that a small batch still spreads over the SMs
    inline constexpr unsigned norm_batched_target_blocks = 256;

    /* where a member's norms go: a pointer or a dense view of them */
    template <typename T>
    DEVSCOPE T* norm_result_ptr(T* p) { return p; }
    template <typename View>
    DEVSCOPE auto norm_result_ptr(View& v) { return v.data(); }

#ifdef HAVE_DEVICE_ARCH
    /**
     * For the calling warp (all lanes): the member and function id of each of the batch
     * positions [base, base + cnt), where a position is a rank among the non-zero functions of
     * the members (member m's positions are [offsets[m], offsets[m+1])). Arg holds the node at
     * index 0 and its number of functions at index 2. One scan of a member's sparsity covers
     * all of its positions in the range, so a chunk costs O(N / warp size) per member in it.
     */
    template <typename Arg>
    DEVSCOPE void nonzero_positions_warp(const Arg* args, const size_type* member_offsets,
                                         size_type num_members, size_type base, size_type cnt,
                                         size_type* members, size_type* fnids) {
      const ScanWarp sw;
      size_type pos = base;
      while (pos < base + cnt) {
        size_type local;
        const size_type m = find_member_for_pos_warp(member_offsets, num_members, pos, &local);
        const size_type end = (member_offsets[m + 1] < base + cnt) ? member_offsets[m + 1] : base + cnt;
        const size_type rank_end = local + (end - pos); // the member's ranks [local, rank_end)
        const auto& node = std::get<0>(args[m]);
        const size_type N = std::get<2>(args[m]);
        size_type count = 0;
        for (size_type b = 0; b < N && count < rank_end; b += sw.nlanes) {
          const size_type i = b + sw.lane;
          const bool nz = (i < N) && node.is_nonzero(i);
          const auto bits = sw.ballot(nz);
          if (nz) {
            const size_type r = count + ScanWarp::popc(bits & ((typename ScanWarp::bits_type(1) << sw.lane) - 1));
            if (r >= local && r < rank_end) {
              members[pos - base + (r - local)] = m;
              fnids[pos - base + (r - local)] = i;
            }
          }
          count += ScanWarp::popc(bits);
        }
        pos = end;
      }
    }
#endif // HAVE_DEVICE_ARCH

    /**
     * One warp per non-zero function of every member: the lanes sum the squares of the
     * function's coefficients and reduce them in the warp (Sqrt: the norm, else its square).
     * A block handles `chunk` (at most norm_batched_chunk) consecutive positions (see
     * nonzero_positions_warp) and writes their norms together: with results through the batch slot they go to
     * mapped host memory, where a separate 8-byte store per function costs a PCIe
     * transaction each (~150 ns per function, whatever the kernel does otherwise), while
     * the norms of consecutive functions of a member are adjacent there.
     */
    template <typename T, Dimension NDIM, typename Arg, bool Sqrt>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void norm_kernel_batched(
      Arg* args,                        // device ptr, size == num_members
      const size_type* member_offsets,  // device ptr, size == num_members+1, over non-zero functions
      size_type num_members,
      size_type total,                  // the non-zero functions of all members
      size_type chunk)                  // positions per block, <= norm_batched_chunk
    {
#ifdef HAVE_DEVICE_ARCH
      SHARED T sums[norm_batched_chunk];
      SHARED T* dsts[norm_batched_chunk];
      SHARED size_type members[norm_batched_chunk];
      SHARED size_type fnids[norm_batched_chunk];
      const unsigned lane = thread_id() % MRA_WARP_SIZE;
      const size_type warps = block_size() / MRA_WARP_SIZE;
      const size_type warp = thread_id() / MRA_WARP_SIZE;
      for (size_type base = blockIdx.x*chunk; base < total; base += size_type(gridDim.x)*chunk) {
        const size_type cnt = (total - base < chunk) ? total - base : chunk;
        if (warp == 0) nonzero_positions_warp(args, member_offsets, num_members, base, cnt, members, fnids);
        SYNCTHREADS();
        /* uniform in the warp: every lane takes every branch below that the warp takes */
        for (size_type i = warp; i < cnt; i += warps) {
          const size_type m = members[i];
          const size_type fn = fnids[i];
          const auto& node = std::get<0>(args[m]); // const: the view is empty where the function is zero
          const auto f = view_at_warp(node, fn);
          T sum = T(0);
          if (f.data() != nullptr) {
            const T* p = f.data();
            const size_type n = f.size();
            /* four independent sums, so that a lane has four loads in flight */
            decltype(sum) s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            size_type e = lane;
            for (; e + 3*MRA_WARP_SIZE < n; e += 4*MRA_WARP_SIZE) {
              const auto a0 = std::abs(p[e]), a1 = std::abs(p[e + MRA_WARP_SIZE]),
                         a2 = std::abs(p[e + 2*MRA_WARP_SIZE]), a3 = std::abs(p[e + 3*MRA_WARP_SIZE]);
              s0 += a0*a0; s1 += a1*a1; s2 += a2*a2; s3 += a3*a3;
            }
            for (; e < n; e += MRA_WARP_SIZE) { const auto a = std::abs(p[e]); s0 += a*a; }
            sum = reduce_warp((s0 + s1) + (s2 + s3), lane, MRA_WARP_SIZE);
          }
          if (lane == 0) {
            sums[i] = Sqrt ? std::sqrt(sum) : sum;
            dsts[i] = norm_result_ptr(std::get<1>(args[m])) + fn;
          }
        }
        SYNCTHREADS();
        if (thread_id() < cnt) *dsts[thread_id()] = sums[thread_id()];
        SYNCTHREADS(); // sums/dsts/members/fnids of the next chunk
      }
#endif // HAVE_DEVICE_ARCH
    }

    /**
     * Launches norm_kernel_batched over `total` non-zero functions (nothing for none). Arg is
     * NormBatchArg or SimpleNormBatchArg; only for translation units compiled with the
     * kernel definitions.
     */
    template <typename T, Dimension NDIM, typename Arg, bool Sqrt>
    void launch_nonzero_norms(Arg* args, const size_type* member_offsets, size_type num_members,
                              size_type total, ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      if (total == 0) return;
      /* 8 warps of 32 lanes (4 of 64); as many functions per block as spread the launch over
       * about norm_batched_target_blocks blocks, between one per warp and norm_batched_chunk
       * (a block's warps take its functions one after another) */
      constexpr unsigned threads = 256;
      size_type chunk = (total + norm_batched_target_blocks - 1) / norm_batched_target_blocks;
      chunk = (chunk < norm_batched_min_chunk) ? size_type(norm_batched_min_chunk)
            : (chunk > norm_batched_chunk) ? size_type(norm_batched_chunk) : chunk;
      const size_type blocks = (total + chunk - 1) / chunk;
      CALL_KERNEL((norm_kernel_batched<T, NDIM, Arg, Sqrt>), blocks, threads, 0, stream,
                  (args, member_offsets, num_members, total, chunk));
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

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
      launch_nonzero_norms<T, NDIM, NormBatchArg<T, NDIM>, false>(args, member_offsets, num_members, total, stream);
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

    /**
     * Called by every member of a batch with the batch_view returned by its
     * `co_await ttg::device::coop<Key<NDIM>>(node_view, result, N, n_nonzero)`
     * (n_nonzero: the node's non-zero functions, as its sparsity counts them);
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
      size_type total_blocks = 0; // the non-zero functions
      for (std::size_t m = 0; m < nb; ++m) total_blocks += batch[m].template get<3>();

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
        const size_type n = b.template get<2>();
        if (slot_results) {
          result = pool.template add_result<T>(slot, result, n, true); // zeroed here
        } else if (n > 0) {
          /* the kernel writes only the non-zero functions: the grouped copy zeroes the rest */
          slot.extra_dsts.push_back(result);
          slot.extra_srcs.push_back(nullptr);
          slot.extra_sizes.push_back(n * sizeof(T));
        }
        slot.args.emplace_back(b.template get<0>(), result, n);
        slot.offsets[m + 1] = slot.offsets[m] + b.template get<3>();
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
