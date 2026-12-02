#ifndef MRA_KERNELS_PROJECT_2LEVEL_H
#define MRA_KERNELS_PROJECT_2LEVEL_H

#include <cstdint>
#include <vector>

#include "mra/kernels/fcoeffs.h"
#include "mra/tensor/combinednode.h"
#include "mra/tensor/functionnode.h"

#ifndef MRA_ENABLE_HOST

namespace mra {

  /**
   * Kernels of the projection with tasks that handle two levels (mra::make_project_combined):
   * the task at a key computes the coefficients of its functions at the key and, where a
   * function continues below it, at the key's children.
   *
   * What a task does for each function at each of its nodes (the key, then its children) is
   * planned on the host: a function that ended above, or is negligible in the box, is Invalid;
   * one that is refined regardless (above its initial level, or must_refine) is Inner; the
   * others are project2_compute and are decided by the kernels, Leaf (coefficients) or Inner
   * (refined further), or Invalid at a child of a key where the function turned out a leaf.
   * The plan travels with the batch's staged bytes (device memory of the batch slot), where
   * the kernels resolve it in place; the last kernel copies it to the member's host memory.
   */
  inline constexpr LeafStatus project2_compute = static_cast<LeafStatus>(3);

  namespace detail {

    /**
     * One member of a batch of make_project_combined: the node at `key` and, with two
     * levels, the slots of the children in the task's packed output.
     */
    template <typename Fn, typename T, Dimension NDIM>
    struct Project2Arg {
      static constexpr size_type num_children = Key<NDIM>::num_children();
      Key<NDIM> key;
      DenseTensorView<Fn, 1> fns;                    // the functors of the node's functions
      SparseTensorView<T, NDIM+1> coeffs;            // at key (empty if computed at no function)
      SparseTensorView<T, NDIM+1> child[num_children]; // the children's slots (two levels only)
      size_type plan_off = 0;                        // the plan: (1+num_children)*N statuses at staged + plan_off
      size_type work_off = 0;                        // the work list: uint32 function ids at staged + work_off
      LeafStatus* result = nullptr;                  // the resolved plan, (1+num_children)*N, mapped host memory
      T trunc = 0;                                   // truncation tolerance at key
      T child_trunc = 0;                             // ... at its children
      bool has_coeffs = false;                       // whether coeffs is allocated
      bool two = false;                              // whether the children are computed
    };

    /**
     * fcoeffs_kernel_impl for function fnid at key into coeffs_view(fnid), with the scratch
     * block_tmp (fcoeffs_tmp_size). Executed by one block; returns whether the function is a
     * leaf at key (valid on the team lead).
     */
    template <typename Fn, typename T, Dimension NDIM>
    DEVSCOPE bool project2_node(
      const Domain<NDIM>& D,
      const T* gldata,
      const Fn& f,
      const Key<NDIM>& key,
      size_type K,
      T* block_tmp,
      const DenseTensorView<T, 2>& phibar_view,
      const DenseTensorView<T, 2>& hgT_view,
      SparseTensorView<T, NDIM+1>& coeffs_view,
      size_type fnid,
      T thresh,
      T truncate_tol,
      const T* data)
    {
      SHARED DenseTensorView<T, NDIM> values, r0, r1, child_values, coeffs;
      SHARED DenseTensorView<T, 2   > x_vec, x;
      SHARED T* workspace;
      if (is_team_lead()) {
        const size_type K2NDIM    = std::pow(K, NDIM);
        const size_type TWOK2NDIM = std::pow(2*K, NDIM);
        values       = DenseTensorView<T, NDIM>(&block_tmp[0], 2*K);
        r0           = DenseTensorView<T, NDIM>(&block_tmp[TWOK2NDIM], K);
        r1           = DenseTensorView<T, NDIM>(&block_tmp[TWOK2NDIM+K2NDIM], 2*K);
        child_values = DenseTensorView<T, NDIM>(&block_tmp[2*TWOK2NDIM+K2NDIM], K);
        x_vec        = DenseTensorView<T, 2   >(&block_tmp[2*TWOK2NDIM+2*K2NDIM], NDIM, K2NDIM);
        x            = DenseTensorView<T, 2   >(&block_tmp[2*TWOK2NDIM+(NDIM+2)*K2NDIM], NDIM, K);
        workspace    = &block_tmp[2*TWOK2NDIM+(NDIM+2)*K2NDIM+NDIM*K];
        coeffs       = coeffs_view(fnid);
      }
      SYNCTHREADS();
      return fcoeffs_kernel_impl(D, gldata, f, key, K, fnid, values, r0, r1, child_values, x_vec, x, workspace,
                                 phibar_view, hgT_view, coeffs, thresh, truncate_tol, data);
    }

    /// step 1: the functions computed at the keys, one block per entry of the work lists
    template <typename Fn, typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void project2_key_kernel(
      Project2Arg<Fn, T, NDIM>* args,
      const size_type* offsets,
      size_type num_members,
      size_type total,
      unsigned char* staged,
      T* scratch,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2> phibar_view,
      const DenseTensorView<T, 2> hgT_view,
      size_type K,
      T thresh,
      const T* data)
    {
      SHARED size_type member, w;
      T* block_tmp = scratch + blockIdx.x*fcoeffs_tmp_size<NDIM>(K);
      for (size_type pos = blockIdx.x; pos < total; pos += gridDim.x) {
        if (is_team_lead()) member = find_member_for_pos(offsets, num_members, pos, &w);
        SYNCTHREADS();
        auto& a = args[member];
        LeafStatus* plan = reinterpret_cast<LeafStatus*>(staged + a.plan_off);
        const size_type fnid = reinterpret_cast<const std::uint32_t*>(staged + a.work_off)[w];
        if (plan[fnid] == project2_compute) {
          const bool leaf = project2_node<Fn, T, NDIM>(D, gldata, a.fns(fnid), a.key, K, block_tmp, phibar_view,
                                                       hgT_view, a.coeffs, fnid, thresh, a.trunc, data);
          if (is_team_lead()) plan[fnid] = leaf ? LeafStatus::Leaf : LeafStatus::Inner;
        }
        SYNCTHREADS(); // member/w, the plan entry and the scratch of the next position
      }
    }

    /**
     * step 2: the functions computed at the children, one block per (entry of the work
     * lists, child); computed only where the function continues at the key (step 1)
     */
    template <typename Fn, typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void project2_child_kernel(
      Project2Arg<Fn, T, NDIM>* args,
      const size_type* offsets,
      size_type num_members,
      size_type total,
      unsigned char* staged,
      T* scratch,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2> phibar_view,
      const DenseTensorView<T, 2> hgT_view,
      size_type K,
      T thresh,
      const T* data)
    {
      constexpr size_type nc = Key<NDIM>::num_children();
      SHARED size_type member, w;
      T* block_tmp = scratch + blockIdx.x*fcoeffs_tmp_size<NDIM>(K);
      for (size_type pos = blockIdx.x; pos < total*nc; pos += gridDim.x) {
        const size_type c = pos % nc;
        if (is_team_lead()) member = find_member_for_pos(offsets, num_members, pos / nc, &w);
        SYNCTHREADS();
        auto& a = args[member];
        if (a.two) {
          const size_type N = a.fns.dim(0);
          LeafStatus* plan = reinterpret_cast<LeafStatus*>(staged + a.plan_off);
          const size_type fnid = reinterpret_cast<const std::uint32_t*>(staged + a.work_off)[w];
          LeafStatus* child_status = &plan[(1+c)*N + fnid];
          if (*child_status == project2_compute) {
            if (plan[fnid] == LeafStatus::Inner) {
              const bool leaf = project2_node<Fn, T, NDIM>(D, gldata, a.fns(fnid), a.key.child_at(c), K, block_tmp,
                                                           phibar_view, hgT_view, a.child[c], fnid, thresh,
                                                           a.child_trunc, data);
              if (is_team_lead()) *child_status = leaf ? LeafStatus::Leaf : LeafStatus::Inner;
            } else {
              SYNCTHREADS(); // every thread read the status
              if (is_team_lead()) *child_status = LeafStatus::Invalid; // ended at the key
            }
          }
        }
        SYNCTHREADS();
      }
    }

    /**
     * step 3, one block per member: zero the coefficients of every function that is not a
     * leaf at a node (the first steps find their functions through the sparsity, which must
     * not change while they run), and copy the resolved plan to the member's host memory
     */
    template <typename Fn, typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void project2_finish_kernel(
      Project2Arg<Fn, T, NDIM>* args,
      size_type num_members,
      const unsigned char* staged)
    {
      constexpr size_type nc = Key<NDIM>::num_children();
      for (size_type m = blockIdx.x; m < num_members; m += gridDim.x) {
        auto& a = args[m];
        const size_type N = a.fns.dim(0);
        const LeafStatus* plan = reinterpret_cast<const LeafStatus*>(staged + a.plan_off);
        for (size_type i = thread_id(); i < (1+nc)*N; i += block_size()) {
          const size_type j = i / N, fnid = i % N;
          const LeafStatus st = plan[i];
          if (st != LeafStatus::Leaf) {
            if (j == 0) {
              if (a.has_coeffs && a.coeffs.is_nonzero(fnid)) a.coeffs.set_zero(fnid);
            } else if (a.two && a.child[j-1].is_nonzero(fnid)) {
              a.child[j-1].set_zero(fnid);
            }
          }
          a.result[i] = st;
        }
      }
    }

    /**
     * The launches of a batch of make_project_combined, after submit_grouped_copy: steps 1
     * to 3 on the slot's stream, with per-block scratch from the pool (grid capped at the
     * device's occupancy).
     */
    template <typename Fn, typename T, Dimension NDIM>
    void launch_project2_batched(
      GroupedBatchPool<Project2Arg<Fn, T, NDIM>>& pool,
      typename GroupedBatchPool<Project2Arg<Fn, T, NDIM>>::slot_t& slot,
      size_type num_members,
      size_type total,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2>& phibar_view,
      const DenseTensorView<T, 2>& hgT_view,
      size_type K,
      T thresh,
      const T* data,
      ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      constexpr size_type nc = Key<NDIM>::num_children();
      // as many threads as the 2K-cubes of the transforms take (see submit_fcoeffs_kernel)
      const Dim3 thread_dims = max_thread_dims(2*K);
      const int threads = thread_dims.x*thread_dims.y*thread_dims.z;
      const auto smem_size = transform_shmem_size<T, NDIM>(2*K);
      unsigned char* staged = const_cast<unsigned char*>(slot.dev_src);
      if (total > 0) {
        const size_type cap1 = kernel_grid_cap(project2_key_kernel<Fn, T, NDIM>, threads, smem_size);
        const size_type cap2 = kernel_grid_cap(project2_child_kernel<Fn, T, NDIM>, threads, smem_size);
        T* scratch = pool.template ensure_scratch<T>(slot, std::max(cap1, cap2)*fcoeffs_tmp_size<NDIM>(K));
        CALL_KERNEL((project2_key_kernel<Fn, T, NDIM>), std::min(total, cap1), thread_dims, smem_size, stream,
                    (slot.dev_args, slot.dev_offsets, num_members, total, staged, scratch, D, gldata,
                     phibar_view, hgT_view, K, thresh, data));
        CALL_KERNEL((project2_child_kernel<Fn, T, NDIM>), std::min(total*nc, cap2), thread_dims, smem_size, stream,
                    (slot.dev_args, slot.dev_offsets, num_members, total, staged, scratch, D, gldata,
                     phibar_view, hgT_view, K, thresh, data));
      }
      CALL_KERNEL((project2_finish_kernel<Fn, T, NDIM>), num_members, thread_dims, 0, stream,
                  (slot.dev_args, num_members, staged));
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

    /**
     * Called by every member of a batch of make_project_combined with the batch view of its
     * `co_await ttg::device::coop<Key<NDIM>>(arg, node, packed, plan, work)`: arg with the
     * member's views (plan_off, work_off and result are filled in here), the node at the key,
     * the packed output (no slots with one level), the plan ((1+num_children)*N statuses,
     * host memory of the member, overwritten with the resolved plan once the batch's stream
     * work completed) and the work list (the functions computed at the key or a child). The
     * leader stages the coefficients' sparsity and the plans with the batch and launches it.
     */
    template <typename Fn, typename T, Dimension NDIM, typename BatchView>
    void submit_project2_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<Project2Arg<Fn, T, NDIM>>& registry,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2>& phibar_view,
      const DenseTensorView<T, 2>& hgT_view,
      size_type K,
      T thresh,
      const T* data,
      size_type total_functions)
    {
      using arg_t = Project2Arg<Fn, T, NDIM>;
      constexpr size_type nc = Key<NDIM>::num_children();
      if (!batch.is_leader()) return;
      BatchRange batch_range("project2", batch.size());

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      const std::size_t max_batch = registry.get_max_batch_size();
      auto& slot = pool.acquire(max_batch, max_batch + 1, max_batch * total_functions * (2*nc + 8));
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();

      /* the staged bytes, per member: the sparsity of the node and of each slot, the plan,
       * the work list (4-byte aligned) */
      auto align16 = [](std::size_t n) { return (n + 15) & ~std::size_t(15); };
      std::vector<std::size_t> member_off(nb + 1, 0);
      std::size_t result_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        const size_type N = batch[m].template get<0>().fns.dim(0);
        const auto& packed = batch[m].template get<2>();
        const std::size_t nwork = batch[m].template get<4>().size();
        std::size_t bytes = N; // the node's sparsity
        for (size_type s = 0; s < packed.num_slots(); ++s) bytes += packed.slot_count(s);
        bytes = align16(bytes) + align16((1+nc)*N) + nwork*sizeof(std::uint32_t);
        member_off[m+1] = member_off[m] + align16(bytes);
        result_bytes += align16((1+nc)*N);
      }
      slot.sparsity.resize(member_off[nb]);
      pool.begin_results(slot, result_bytes);

      for (std::size_t m = 0; m < nb; ++m) {
        arg_t a = batch[m].template get<0>();
        auto& node = batch[m].template get<1>();
        auto& packed = batch[m].template get<2>();
        auto& plan = batch[m].template get<3>();
        const auto& work = batch[m].template get<4>();
        const size_type N = a.fns.dim(0);
        unsigned char* base = &slot.sparsity[member_off[m]];
        std::size_t off = 0;
        if (a.has_coeffs) {
          sparsity_to_bytes(node.coeffs().sparsity(), reinterpret_cast<SparsityState*>(base), N);
          slot.extra_dsts.push_back(const_cast<T*>(node.coeffs().buffer().device_ptr_on(device)));
          slot.extra_srcs.push_back(base);
          slot.extra_sizes.push_back(N);
        }
        off += N;
        if (packed.num_slots() > 0) {
          T* packed_dev = const_cast<T*>(packed.buffer().device_ptr_on(device));
          for (size_type s = 0; s < packed.num_slots(); ++s) {
            std::memcpy(base + off, packed.slot_sparsity_data(s), packed.slot_count(s));
            slot.extra_dsts.push_back(packed_dev + packed.slot_offset(s));
            slot.extra_srcs.push_back(base + off);
            slot.extra_sizes.push_back(packed.slot_count(s));
            off += packed.slot_count(s);
          }
        }
        off = align16(off);
        a.plan_off = member_off[m] + off;
        std::memcpy(base + off, plan.data(), (1+nc)*N);
        off += align16((1+nc)*N);
        a.work_off = member_off[m] + off;
        std::memcpy(base + off, work.data(), work.size()*sizeof(std::uint32_t));
        a.result = pool.template add_result<LeafStatus>(slot, plan.data(), (1+nc)*N, false);
        slot.args.push_back(a);
        slot.offsets[m + 1] = slot.offsets[m] + work.size();
      }
      const size_type total = slot.offsets[nb];

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, nb, slot.offsets.size(), pool.device_id, stream);
      launch_project2_batched<Fn, T, NDIM>(pool, slot, static_cast<size_type>(nb), total, D, gldata, phibar_view,
                                           hgT_view, K, thresh, data, stream);
      pool.mark_submitted(slot, stream);
    }

  } // namespace detail

} // namespace mra

#endif // !MRA_ENABLE_HOST

#endif // MRA_KERNELS_PROJECT_2LEVEL_H
