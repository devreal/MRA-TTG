#ifndef MRA_KERNELS_RECONSTRUCT_H
#define MRA_KERNELS_RECONSTRUCT_H

#include <tuple>
#include <utility>
#include <mutex>
#include <sstream>
#include <vector>
#include <iostream>

#include "mra/misc/device_batch_pool.h"
#include "mra/misc/packed_member.h"
#include "mra/tensor/sparsitymanager.h"
#include "mra/misc/key.h"
#include "mra/misc/maxk.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/kernels/transform.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/child_slice.h"
#include "mra/ops/functions.h"

namespace mra {

  template<mra::Dimension NDIM>
  SCOPE size_type reconstruct_tmp_size(size_type K) {
    const size_type TWOK2NDIM = std::pow(2*K,NDIM);
    return 3*TWOK2NDIM; // s, tmp_node & workspace
  }

  namespace detail {

    /**
     * kernel for reconstruct
     */

    template<typename T, Dimension NDIM>
    DEVSCOPE void reconstruct_kernel_impl(
      Key<NDIM> key,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<NDIM> auto& node,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<NDIM> auto& from_parent,
      concepts::TensorView<NDIM> auto& s,
      concepts::TensorView<NDIM> auto& tmp_node,
      T* workspace,
      concepts::TensorViewArray<NDIM, Key<NDIM>::num_children()> auto& r_arr,
      concepts::TensorView<NDIM> auto& result,
      concepts::TensorView<NDIM> auto& ns)
    {
      s = 0.0;
      tmp_node = node;
      auto child_slice = get_child_slice<NDIM>(key, K, 0);
      // TODO: MADNESS seems to have the parent node already in place on reconstruct. What is going on here?
      if (key.level() > 0) {
        if (accumulate_NS) {
          tmp_node(child_slice) += from_parent;
        } else {
          tmp_node(child_slice) = from_parent;
        }
      }
      // [s|d] is this node's non-standard block (see make_nonstandard)
      if (!ns.empty()) {
        ns = tmp_node;
      }
      //if (accumulate_NS && key.level() != 0) tmp_node(child_slice) += from_parent;
      //std::cout << "MRA-RECONSTRUCT tmp_node " << key << "\n" << tmp_node << std::endl;

      //unfilter<T,K,NDIM>(node.get().coeffs, s);
      transform(tmp_node, hg, s, workspace);

      //std::cout << "MRA-RECONSTRUCT " << key << " node norm " << normf(node)
      //          << " from_parent norm " << normf(from_parent) << " s norm " << normf(s) << std::endl;
      //std::cout << "MRA-RECONSTRUCT S " << key << "\n" << s << std::endl;
      /* extract all r from s
      * NOTE: we could do this on 1<<NDIM blocks but the benefits would likely be small */
      for (size_type i = 0; i < key.num_children(); ++i) {
        auto child_slice = get_child_slice<NDIM>(key, K, i);
        /* tmp layout: 2K^NDIM for s, K^NDIM for workspace, [K^NDIM]* for r fields */
        auto& r = r_arr[i];
        if (r.empty()) {
          /* child is zero so skip */
          continue;
        }
        r = s(child_slice);
      }

      // extract the result from the input node
      if (!result.empty()) {
        result = from_parent;
      }
    }


    /**
     * Does the actual per-fnid setup work (finding fnid, rebinding
     * s/tmp_node/node/from_parent/block_r_arr/result to this function's
     * slice of the batch), on behalf of the team lead only. Deliberately
     * factored into its own function -- called from inside
     * `if (is_t0) { ... }` in reconstruct_process_one below -- rather than
     * inlined there directly: nvcc was observed to miscompile the
     * surrounding if(is_t0){...} SYNCTHREADS() pattern when this body was
     * inlined, corrupting SHARED state (and even plain register-local
     * values like is_t0 itself) by the time execution reaches the code
     * after the barrier, for every thread including the one that did the
     * writing. A real function-call boundary discards all of this
     * function's own local/register state on return, leaving only the
     * genuinely-SHARED outputs (passed by reference) to cross the barrier
     * -- which sidesteps whatever register-liveness bug the inlined form
     * was hitting.
     *
     * Every parameter that would naturally be an abbreviated
     * `concepts::TensorView<...> auto&` is instead spelled out as its own
     * named template parameter (NodeViewT, FPViewT, ...), deduced from the
     * call site exactly as an abbreviated-auto parameter would be --
     * confirmed load-bearing, not stylistic: compiling this file with a
     * different nvcc release (12.9) crashes the front end outright with
     * "internal error: assertion failed ... in
     * check_name_hiding_by_template_parameters" pointing at this
     * function's closing brace, when it mixes explicit template parameters
     * (T, NDIM) with this many abbreviated-auto parameters. 13.3 doesn't
     * crash on this shape, but the surrounding investigation (an
     * overload-resolution ranking bug that made two independent,
     * syntactically-correct SFINAE exclusions get ignored; a plain local
     * bool reading back wrong for the writing thread across a
     * __syncthreads() barrier with racecheck reporting 0 hazards; and,
     * under -G, a hard jump to PC 0 at this call boundary) points at the
     * same underlying template-parameter-resolution confusion, just
     * miscompiling silently instead of crashing. Named template parameters
     * sidestep it entirely.
     */
    template<typename T, Dimension NDIM, typename NodeViewT, typename FPViewT, typename RArrT, typename ResultViewT,
             typename NSViewT, typename ST, typename TmpNodeT, typename NodeT, typename FromParentT, typename BlockRArrT,
             typename ResultT, typename NST>
    DEVSCOPE void reconstruct_process_one_leader(
      const NodeViewT& node_view,
      T* tmp_ptr,
      const FPViewT& from_parent_view,
      RArrT& r_arr,
      ResultViewT& result_view,
      NSViewT& ns_view,
      size_type N,
      size_type K,
      size_type tmp_pos,
      size_type tmp_slot,
      ST& s,
      TmpNodeT& tmp_node,
      T*& workspace,
      NodeT& node,
      FromParentT& from_parent,
      BlockRArrT& block_r_arr,
      ResultT& result,
      NST& ns,
      size_type found_fnid,
      size_type& fnid)
    {
      fnid = found_fnid;

      T* block_tmp_ptr = &tmp_ptr[tmp_slot*reconstruct_tmp_size<NDIM>(K)];
      const size_type TWOK2NDIM = std::pow(2*K,NDIM);
      s           = DenseTensorView<T, NDIM>(&block_tmp_ptr[0], 2*K);
      tmp_node    = DenseTensorView<T, NDIM>(&block_tmp_ptr[1*TWOK2NDIM], 2*K);
      workspace   = &block_tmp_ptr[2*TWOK2NDIM];

      node = node_view(fnid);
      from_parent = from_parent_view(fnid);
      for (size_type i = 0; i < Key<NDIM>::num_children(); ++i) {
        if (r_arr[i].is_zero(fnid)) {
          block_r_arr[i] = DenseTensorView<T, NDIM>(); // dummy view since reconstruct_kernel_impl expects a non-const view for all children
        } else {
          block_r_arr[i] = r_arr[i](fnid);
        }
      }
      if (!result_view.is_zero(fnid)) {
        result = result_view(fnid);
      } else {
        result = DenseTensorView<T, NDIM>(); // dummy view since reconstruct_kernel_impl
      }
      if (!ns_view.is_zero(fnid)) {
        ns = ns_view(fnid);
      } else {
        ns = DenseTensorView<T, NDIM>(); // no non-standard output for this function
      }
    }

    /**
     * Processes one function of one node: the per-block body shared by both
     * the unbatched reconstruct_kernel below and reconstruct_kernel_batched
     * further down -- there is exactly one copy of this logic to maintain
     * instead of two near-identical grid-stride loops. tmp_ptr is this
     * member's own base pointer (i.e. already offset to this node, not
     * indexed by a global block id) -- the per-fnid offset into it is
     * computed here, from fnid.
     */
    template<typename T, Dimension NDIM>
    DEVSCOPE void reconstruct_process_one(
      Key<NDIM> key,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<NDIM+1> auto& node_view,
      T* tmp_ptr,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<NDIM+1> auto& from_parent_view,
      concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto& r_arr,
      concepts::TensorView<NDIM+1> auto& result_view,
      concepts::TensorView<NDIM+1> auto& ns_view,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      T* ns_norms = nullptr)
    {
      const bool is_t0 = (0 == thread_id());
      SHARED T ns_normsq;

      /* pick the r's for this function */
      SHARED std::array<decltype(r_arr[0](0)), Key<NDIM>::num_children()> block_r_arr;
      SHARED DenseTensorView<T, NDIM> s, tmp_node;
      SHARED T* workspace;
      SHARED DenseTensorView<const T, NDIM> node;
      SHARED DenseTensorView<const T, NDIM> from_parent;
      SHARED DenseTensorView<T, NDIM> result;
      SHARED DenseTensorView<T, NDIM> ns;
      SHARED size_type fnid;

      // The function id of this position, searched for by the first warp.
      // node_view/from_parent_view/result_view/r_arr[0..7] together have
      // exactly n_nonzero positions where at least one is non-zero, so
      // this always finds a valid function id -- see
      // submit_reconstruct_kernel. result_view/r_arr must be included: a
      // leaf/inner position can have an exactly-zero node/from_parent
      // *value* yet still need its output slot visited (see
      // mra/tasks/reconstruct.h's work_sparsity comment). ns_view needs no
      // place in this union: it is only non-zero where node or from_parent is.
      size_type found_fnid = N;
#ifdef HAVE_DEVICE_ARCH
      if (thread_id() < MRA_WARP_SIZE)
#endif
      {
        found_fnid = find_nth_nonzero_any_with_result_warp(N, tmp_pos, node_view, from_parent_view, result_view, r_arr,
                                                           std::make_index_sequence<Key<NDIM>::num_children()>{});
      }
      if (is_t0) {
        reconstruct_process_one_leader<T, NDIM>(node_view, tmp_ptr, from_parent_view, r_arr, result_view, ns_view,
                                                N, K, tmp_pos, tmp_slot,
                                                s, tmp_node, workspace, node, from_parent, block_r_arr, result, ns,
                                                found_fnid, fnid);
      }
      SYNCTHREADS();
      reconstruct_kernel_impl(key, K, accumulate_NS, node, hg, from_parent, s, tmp_node, workspace, block_r_arr, result,
                              ns);
      /* the norm of the non-standard block of the function, into host memory (see
       * ReconstructBatchArg): what make_convolution's norm task would compute from it */
      if (ns_norms != nullptr) {
        SYNCTHREADS(); // ns is complete
        if (!ns.empty()) {
          sumabssq(ns, &ns_normsq);
          SYNCTHREADS();
          if (is_t0) ns_norms[fnid] = std::sqrt(ns_normsq);
        }
      }
    }

#if defined(MRA_CHECK_NORMS)
    /**
     * Debug-only, launched as its OWN kernel (grid of 1 block) immediately
     * before reconstruct_kernel below, on the same stream -- NOT inlined
     * into reconstruct_kernel itself. See
     * compress_verify_sparsity_kernel's comment (mra/kernels/compress.h)
     * for why: a check in block 0 of reconstruct_kernel would race against
     * every other block's call into find_nth_nonzero_any in that SAME
     * launch, and CUDA gives no ordering guarantee between concurrently
     * running blocks -- if another block hits that assert first, the whole
     * context aborts immediately and this check's own THROWF (even if it
     * also would have fired) never gets to print. A separate, prior kernel
     * on the same stream sidesteps this entirely.
     *
     * n_nonzero was computed host-side (mra/tasks/reconstruct.h's
     * work_sparsity, now a union over node/from_parent *and* result/r_arr's
     * host sparsity -- result/r_arr's own criteria, from_parent.is_leaf and
     * "from_parent is Inner" respectively, are independent of node/from_parent's
     * *value* sparsity, so they must be folded into the same union used here);
     * nothing scatters that result into node_view/from_parent_view/result_view/
     * r_arr's own device bitfields, so the two are only consistent if whatever
     * populated those bitfields agrees with work_sparsity.
     */
    template<typename T, Dimension NDIM>
    GLOBALSCOPE void reconstruct_verify_sparsity_kernel_single(
      Key<NDIM> key,
      size_type N,
      size_type n_nonzero,
      const concepts::TensorView<NDIM+1> auto node_view,
      const concepts::TensorView<NDIM+1> auto from_parent_view,
      concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto r_arr,
      concepts::TensorView<NDIM+1> auto result_view)
    {
      if (is_team_lead()) {
        const size_type actual = count_union_nonzero_with_result(N, node_view, from_parent_view, result_view, r_arr,
                                                                  std::make_index_sequence<Key<NDIM>::num_children()>{});
        if (actual != n_nonzero) {
          // DEBUG: see reconstruct_verify_sparsity_kernel's (batched)
          // matching breakdown for why this is here.
          printf("RECONSTRUCT-VERIFY-BREAKDOWN key=(%d,[%lld,%lld,%lld]) n_nonzero=%llu actual=%llu N=%llu\n",
                 (int)key.level(), (long long)key.translation()[0], (long long)key.translation()[1],
                 (long long)key.translation()[2], (unsigned long long)n_nonzero, (unsigned long long)actual,
                 (unsigned long long)N);
          for (size_type i = 0; i < N; ++i) {
            printf("  i=%llu node=%d from_parent=%d result=%d r_arr=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                   (unsigned long long)i,
                   (int)node_view.is_nonzero(i), (int)from_parent_view.is_nonzero(i),
                   (int)result_view.is_nonzero(i),
                   (int)r_arr[0].is_nonzero(i), (int)r_arr[1].is_nonzero(i),
                   (int)r_arr[2].is_nonzero(i), (int)r_arr[3].is_nonzero(i),
                   (int)r_arr[4].is_nonzero(i), (int)r_arr[5].is_nonzero(i),
                   (int)r_arr[6].is_nonzero(i), (int)r_arr[7].is_nonzero(i));
          }
          THROWF("reconstruct_kernel: n_nonzero mismatch at level %d: host=%llu device=%llu (N=%llu)\n",
                 (int)key.level(), (unsigned long long)n_nonzero, (unsigned long long)actual, (unsigned long long)N);
        }
      }
    }
#endif // MRA_CHECK_NORMS

    template<typename T, Dimension NDIM>
    GLOBALSCOPE void
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    reconstruct_kernel(
      Key<NDIM> key,
      size_type N,
      size_type n_nonzero,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<NDIM+1> auto node_view,
      T* tmp_ptr,
      const concepts::TensorView<2> auto hg,
      const concepts::TensorView<NDIM+1> auto from_parent_view,
      concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto r_arr,
      concepts::TensorView<NDIM+1> auto result_view,
      concepts::TensorView<NDIM+1> auto ns_view)
    {
      for (size_type pos = blockIdx.x; pos < n_nonzero; pos += gridDim.x){
        reconstruct_process_one<T, NDIM>(key, K, accumulate_NS, node_view, tmp_ptr, hg,
                                         from_parent_view, r_arr, result_view, ns_view, N, pos, pos);
      }
    }
  } // namespace detail

  template<typename T, Dimension NDIM>
  void submit_reconstruct_kernel(
    const Key<NDIM>& key,
    size_type N,
    size_type n_nonzero,
    size_type K,
    bool accumulate_NS,
    const concepts::TensorView<NDIM+1> auto& node,
    const concepts::TensorView<2> auto& hg,
    const concepts::TensorView<NDIM+1> auto& from_parent,
    const concepts::TensorViewArray<NDIM+1, mra::Key<NDIM>::num_children()> auto& r_arr,
    concepts::TensorView<NDIM+1> auto& result,
    concepts::TensorView<NDIM+1> auto& ns,
    T* tmp,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
#if defined(MRA_CHECK_NORMS)
    // Separate, prior kernel on the same stream -- see
    // reconstruct_verify_sparsity_kernel_single's comment for why this must
    // not be inlined into reconstruct_kernel itself (a same-launch race
    // against find_nth_nonzero_any's assert in other blocks would let this
    // check's own diagnostic go unprinted).
    CALL_KERNEL((detail::reconstruct_verify_sparsity_kernel_single<T, NDIM>), 1, 32, 0, stream,
                (key, N, n_nonzero, node, from_parent, r_arr, result));
    checkSubmit();
#endif // MRA_CHECK_NORMS

    Dim3 thread_dims = max_thread_dims(2*K);
    auto smem_size = transform_shmem_size<T, NDIM>(2*K);
    //CONFIGURE_KERNEL((detail::reconstruct_kernel<T, NDIM>), smem_size);
    CALL_KERNEL(detail::reconstruct_kernel, n_nonzero, thread_dims, smem_size, stream,
      (key, N, n_nonzero, K, accumulate_NS, node, tmp, hg, from_parent, r_arr, result, ns));
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /**
     * One launch of the reconstruct kernel by a task of make_nonstandard_2level: a node,
     * the scaling coefficients from its parent, the scaling coefficients of the children
     * that are written (r_arr, empty views for the others) and the non-standard block.
     * n_nonzero is the size of the union of the sparsity of node, from_parent and r_arr.
     */
    template <typename T, Dimension NDIM>
    struct Reconstruct2Launch {
      Key<NDIM> key;
      SparseTensorView<T, NDIM+1> node;
      SparseTensorView<T, NDIM+1> from_parent;
      std::array<SparseTensorView<T, NDIM+1>, Key<NDIM>::num_children()> r_arr;
      SparseTensorView<T, NDIM+1> ns;
      size_type n = 0;
      size_type n_nonzero = 0;
      T* ns_norms = nullptr; // the norms of ns's functions, or nullptr (see ReconstructBatchArg)
    };

  } // namespace detail

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the reconstruct kernel, used by ttg::device::coop()/
   * TT::set_batch_matcher() in mra/tasks/reconstruct.h. Batching is
   * unrestricted (any level, any position): reconstruct's only "operator
   * data" is hg -- a single two-scale filter matrix from FunctionData that is
   * bitwise identical for every node regardless of level or position (see
   * mra/misc/functiondata.h). K/accumulate_NS/hg are therefore true batch-wide
   * kernel parameters, same as K/is_ns/hgT for compress; only the per-node
   * views/scratch/child-views and `key` (needed for reconstruct_kernel_impl's
   * `key.level() > 0` check) travel per member.
   */
  namespace detail {

    /**
     * Per-member argument bundle for reconstruct_kernel_batched. key is
     * carried because reconstruct_kernel_impl reads key.level() to decide
     * whether to inject from_parent at all -- that really does vary member to
     * member once level is no longer a matching constraint.
     */
    template <typename T, Dimension NDIM>
    using ReconstructBatchArg = std::tuple<
      Key<NDIM>,                                                          // key
      SparseTensorView<T, NDIM+1>,                                        // node_view (compressed node coeffs)
      // No per-member tmp field anymore: every member's scratch comes out of
      // one shared, occupancy-sized pool instead (see GroupedBatchPool::
      // ensure_scratch / submit_reconstruct_kernel_batched), indexed by
      // blockIdx.x rather than this member's own local position.
      SparseTensorView<T, NDIM+1>,                                        // from_parent_view
      std::array<SparseTensorView<T, NDIM+1>, Key<NDIM>::num_children()>, // r_arr (the 8 children)
      SparseTensorView<T, NDIM+1>,                                        // result_view (leaf output)
      SparseTensorView<T, NDIM+1>,                                        // ns_view (non-standard output, may be empty)
      size_type,                                                         // n: number of functions this member contributes
      /* the norms of ns's functions (n values), or nullptr: pinned host memory, written at
       * its host address (unified addressing) where ns is non-zero */
      T*
      // No sparsity_offset field anymore: sparsity scatter is done as part
      // of the H2D transfer itself now (see
      // submit_reconstruct_batch_leader/submit_grouped_copy's comments), not
      // by a device kernel reading an offset out of this struct.
    >;

    /* Named indices into ReconstructBatchArg, so callers don't sprinkle magic
     * std::get<N> numbers across the kernel, submit function, and marshaling loop. */
    struct ReconstructBatchArgIdx {
      static constexpr std::size_t key             = 0;
      static constexpr std::size_t node_view       = 1;
      static constexpr std::size_t from_parent_view = 2;
      static constexpr std::size_t r_arr           = 3;
      static constexpr std::size_t result_view     = 4;
      static constexpr std::size_t ns_view         = 5;
      static constexpr std::size_t n               = 6;
      static constexpr std::size_t ns_norms        = 7;
    };

    /**
     * One combined launch covering every non-zero (node OR from_parent)
     * function position across all members of the batch, flattened into a
     * single 1D grid of size total_nonzero -- no padding blocks for members
     * with fewer functions than others, no blocks wasted on positions
     * already known to be zero in both node and from_parent. member_offsets
     * (size num_members+1) names, for a given global grid position, which
     * member a block belongs to and that member's own compact local
     * position (find_member_for_pos, an O(num_members) scan -- cheap since
     * num_members is small); reconstruct_process_one's team lead then turns
     * that local position into a real function id via an on-device union
     * scan of that member's own node_view/from_parent_view sparsity
     * (find_nth_nonzero_any). This makes reconstruct_kernel_batched a thin
     * wrapper: look up one work item and hand off to the exact same
     * per-(node, function) body reconstruct_kernel itself uses
     * (reconstruct_process_one, defined above with reconstruct_kernel_impl).
     */
    template<typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void reconstruct_kernel_batched(
      ReconstructBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets,        // device ptr, size == num_members+1
      size_type num_members,
      size_type total_nonzero,
      T* shared_tmp,                          // one shared, occupancy-sized scratch pool for
                                               // the whole launch -- indexed by blockIdx.x, not
                                               // per-member (see GroupedBatchPool::ensure_scratch)
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<2> auto hg)
    {
      using idx = ReconstructBatchArgIdx;
      SHARED size_type member;
      SHARED size_type local_pos;

      for (size_type pos = blockIdx.x; pos < total_nonzero; pos += gridDim.x) {
        if (is_team_lead()) {
          member = find_member_for_pos(member_offsets, num_members, pos, &local_pos);
        }
        SYNCTHREADS();
        auto& arg = args[member];
        const size_type member_N = std::get<idx::n>(arg);

        reconstruct_process_one<T, NDIM>(std::get<idx::key>(arg), K, accumulate_NS,
                                         std::get<idx::node_view>(arg), shared_tmp, hg,
                                         std::get<idx::from_parent_view>(arg), std::get<idx::r_arr>(arg),
                                         std::get<idx::result_view>(arg), std::get<idx::ns_view>(arg),
                                         member_N, local_pos, blockIdx.x, std::get<idx::ns_norms>(arg));
      }
    }

#if defined(MRA_CHECK_NORMS)
    /**
     * Debug-only: cross-checks, for every member, that the flattened launch
     * grid's slice for that member (member_offsets[m+1] - member_offsets[m],
     * a running sum of each member's own host-computed n_nonzero -- see
     * submit_reconstruct_batch_leader) agrees with a fresh on-device union
     * scan of that same member's node_view/from_parent_view/result_view/
     * r_arr[0..7] -- result/r_arr's own criteria (from_parent.is_leaf, and
     * "from_parent is Inner" per child) are independent of node/from_parent's
     * *value* sparsity, so they must be part of this union too (see
     * mra/tasks/reconstruct.h's work_sparsity comment). Nothing scatters the
     * host union result into these views' own bitfields, so the two can
     * silently drift apart. One block per member. Launched (gated by
     * MRA_CHECK_NORMS) immediately before reconstruct_kernel_batched in
     * submit_reconstruct_kernel_batched.
     */
    template <typename T, Dimension NDIM>
    GLOBALSCOPE void reconstruct_verify_sparsity_kernel(
      ReconstructBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets)        // device ptr, size == num_members+1
    {
      using idx = ReconstructBatchArgIdx;

      const size_type member = blockIdx.x;
      if (is_team_lead()) {
        auto& arg = args[member];
        const size_type member_N = std::get<idx::n>(arg);
        const size_type expected = member_offsets[member + 1] - member_offsets[member];
        auto& node_view = std::get<idx::node_view>(arg);
        auto& from_parent_view = std::get<idx::from_parent_view>(arg);
        auto& r_arr = std::get<idx::r_arr>(arg);
        auto& result_view = std::get<idx::result_view>(arg);
        const size_type actual = count_union_nonzero_with_result(member_N, node_view, from_parent_view, result_view, r_arr,
                                                                  std::make_index_sequence<Key<NDIM>::num_children()>{});
        if (actual != expected) {
          // DEBUG: dump every view's per-position bit before trapping, so
          // the exact source of the discrepancy (which view, which fnid) is
          // visible instead of just the aggregate counts.
          auto member_key = std::get<idx::key>(arg);
          printf("RECONSTRUCT-VERIFY-BREAKDOWN member=%llu key=(%d,[%lld,%lld,%lld]) expected=%llu actual=%llu N=%llu\n",
                 (unsigned long long)member, (int)member_key.level(),
                 (long long)member_key.translation()[0], (long long)member_key.translation()[1],
                 (long long)member_key.translation()[2],
                 (unsigned long long)expected, (unsigned long long)actual, (unsigned long long)member_N);
          for (size_type i = 0; i < member_N; ++i) {
            printf("  i=%llu node=%d from_parent=%d result=%d r_arr=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                   (unsigned long long)i,
                   (int)node_view.is_nonzero(i), (int)from_parent_view.is_nonzero(i),
                   (int)result_view.is_nonzero(i),
                   (int)r_arr[0].is_nonzero(i), (int)r_arr[1].is_nonzero(i),
                   (int)r_arr[2].is_nonzero(i), (int)r_arr[3].is_nonzero(i),
                   (int)r_arr[4].is_nonzero(i), (int)r_arr[5].is_nonzero(i),
                   (int)r_arr[6].is_nonzero(i), (int)r_arr[7].is_nonzero(i));
          }
          THROWF("reconstruct_kernel_batched: n_nonzero mismatch for batch member %llu: "
                 "host=%llu device=%llu (N=%llu)\n",
                 (unsigned long long)member, (unsigned long long)expected,
                 (unsigned long long)actual, (unsigned long long)member_N);
        }
      }
    }
#endif // MRA_CHECK_NORMS

    /**
     * One launch of reconstruct_kernel_batched over num_members members (args and
     * member_offsets on the device), with the slot's occupancy-sized scratch. Launches on
     * the same stream may share the slot: they run one after the other.
     */
    template <typename T, Dimension NDIM>
    void launch_reconstruct_kernel_batched(
      GroupedBatchPool<ReconstructBatchArg<T, NDIM>>& pool,
      typename GroupedBatchPool<ReconstructBatchArg<T, NDIM>>::slot_t& slot,
      ReconstructBatchArg<T, NDIM>* args,
      const size_type* member_offsets,
      size_type num_members,
      size_type total_nonzero,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<2> auto& hg,
      ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      Dim3 thread_dims = max_thread_dims(2*K);
      auto smem_size = transform_shmem_size<T, NDIM>(2*K);
      const int threads = static_cast<int>(thread_dims.x) * static_cast<int>(thread_dims.y) * static_cast<int>(thread_dims.z);

      // total_nonzero can run into the thousands for a large batch, far beyond
      // what the device can run concurrently -- cap the grid at actual
      // occupancy and let reconstruct_kernel_batched's own grid-stride loop
      // (see its comment) pick up the rest, rather than submitting one
      // immediately-resident block per position.
      // Scratch is sized from grid_cap -- a fixed bound for this kernel/device,
      // independent of total_nonzero -- not from grid_x, so ensure_scratch's
      // first allocation already covers every later launch and never needs to
      // grow (see its comment for why growing it would be unsafe).
      size_type grid_cap = kernel_grid_cap(reconstruct_kernel_batched<T, NDIM, SparseTensorView<T, 2>>, threads, smem_size);
      size_type grid_x = std::min<size_type>(total_nonzero, grid_cap);
      T* shared_tmp = pool.template ensure_scratch<T>(slot, static_cast<std::size_t>(grid_cap) * reconstruct_tmp_size<NDIM>(K));

      // an empty grid (no nonzero function in the batch) is an invalid launch
      if (grid_x > 0) {
        CALL_KERNEL((reconstruct_kernel_batched<T, NDIM>), grid_x, thread_dims, smem_size, stream,
                    (args, member_offsets, num_members, total_nonzero, shared_tmp, K, accumulate_NS, hg));
      }
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  } // namespace detail

  /**
   * Batched counterpart of submit_reconstruct_kernel: launches one kernel on
   * behalf of every member already marshaled into slot.args (by the caller,
   * via detail::submit_reconstruct_batch_leader below), sharing only (K,
   * accumulate_NS, hg) across the whole batch. Grid is 1D over total_nonzero
   * -- see reconstruct_kernel_batched's comment for why. slot.offsets carries
   * the small per-member offsets array (size num_members+1), assembled by
   * submit_reconstruct_batch_leader alongside slot.args and slot.extra_dsts/
   * extra_srcs/extra_sizes (the per-member r_arr[0..7]/result scatter
   * destinations -- see submit_grouped_copy's comment) in the same
   * GroupedBatchPool slot -- one event for the whole launch instead of
   * separate ones per region.
   */
  template<typename T, Dimension NDIM>
  void submit_reconstruct_kernel_batched(
    detail::GroupedBatchPool<detail::ReconstructBatchArg<T, NDIM>>& pool,
    typename detail::GroupedBatchPool<detail::ReconstructBatchArg<T, NDIM>>::slot_t& slot,
    size_type total_nonzero,
    size_type K,
    bool accumulate_NS,
    const concepts::TensorView<2> auto& hg,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    using idx = detail::ReconstructBatchArgIdx;
    using arg_t = detail::ReconstructBatchArg<T, NDIM>;
    const size_type num_members = static_cast<size_type>(slot.args.size());

    // Single combined H2D transfer for args/offsets, plus every member's
    // r_arr[0..7]/result scatter destination copy -- see
    // submit_grouped_copy.
    detail::submit_grouped_copy<arg_t>(slot, num_members, slot.offsets.size(), pool.device_id, stream);

#if defined(MRA_CHECK_NORMS)
    // Debug-only: verify the flattened grid's per-member slice (derived from
    // each member's host-computed n_nonzero) still matches a fresh on-device
    // union scan of that member's node_view/from_parent_view/result_view/
    // r_arr -- see reconstruct_verify_sparsity_kernel's comment for why these
    // can drift. Must run AFTER submit_grouped_copy above: result_view/r_arr
    // are freshly-allocated output tensors whose device-side sparsity
    // bitfield is only ever populated by that transfer (unlike node_view/
    // from_parent_view, already correctly set by their producing tasks) --
    // checking them before that transfer reads whatever stale/uninitialized
    // bytes happened to occupy that device allocation previously.
    CALL_KERNEL((detail::reconstruct_verify_sparsity_kernel<T, NDIM>), num_members, 32, 0, stream,
                (slot.dev_args, slot.dev_offsets));
    checkSubmit();
#endif // MRA_CHECK_NORMS

    detail::launch_reconstruct_kernel_batched<T, NDIM>(pool, slot, slot.dev_args, slot.dev_offsets, num_members,
                                                       total_nonzero, K, accumulate_NS, hg, stream);
    pool.mark_submitted(slot, stream);
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /**
     * Shared by do_reconstruct in mra/tasks/reconstruct.h: given the
     * batch_view returned by its own `co_await ttg::device::coop<Key<NDIM>>(...)`
     * (which must stay inline in the coroutine -- only the ordinary,
     * non-suspending code below is worth sharing), marshal every member into
     * the current device's pool and submit one combined kernel launch if this
     * task is the batch's leader.
     *
     * Sparsity: each member also passes its own real r_arr (the array of 8
     * FunctionsReconstructedNode children, not just their views) and result
     * node through coop() (get<5>()/get<6>()), plus the non-standard node
     * of make_nonstandard (get<9>(), empty in make_reconstruct), so this leader can read their
     * RangeSparsityBase-backed sparsity directly (no per-member
     * SparsityManager/MockTensor allocation), stage every member's
     * [r_arr[0] bytes]...[r_arr[7] bytes][result bytes] span into the slot's
     * own pinned sparsity region (part of the same GroupedBatchPool slot as
     * slot.args/slot.offsets, not the separate process-wide pool
     * SparsityManager uses for non-batched pushes -- see sparsitymanager.h),
     * and queue nine direct copies per member -- from each staged slice
     * straight to that tensor's own device buffer, which coincides exactly
     * with where its inline sparsity bitfield starts (see
     * submit_grouped_copy's comment) -- as entries in slot.extra_dsts/
     * extra_srcs/extra_sizes, which submit_reconstruct_kernel_batched's
     * single submit_grouped_copy call scatters to their final destinations
     * before the compute kernel runs.
     *
     * Flattening: each member also passes its own n_nonzero (get<7>())
     * through coop() -- already computed independently of batching,
     * per-member, in mra/tasks/reconstruct.h. The leader turns those into a
     * tiny (num_members+1)-entry offsets array (a running sum of
     * n_nonzero), so the combined kernel can launch exactly total_nonzero
     * blocks and each one can find its member with an O(num_members) scan
     * (find_member_for_pos) instead of indexing a per-function list -- see
     * reconstruct_kernel_batched.
     *
     * `total_functions` is the whole FunctionSet's total function count
     * (fixed for this operation's entire run, unlike any single member's
     * own structural N) -- used only to size the sparsity-byte staging
     * pool's first allocation to a fixed upper bound
     * (max_batch_size * (num_children+1) * total_functions), so it never
     * needs to grow after that.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_reconstruct_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<ReconstructBatchArg<T, NDIM>>& registry,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<2> auto& hg,
      size_type total_functions)
    {
      if (!batch.is_leader()) return;
      BatchRange batch_range("reconstruct", batch.size());

      constexpr size_type num_children = Key<NDIM>::num_children();

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);

      // Args/offsets regions sized to a fixed upper bound (max_batch_size,
      // +1 for offsets), and the sparsity staging region to
      // (num_children+1)*max_batch_size*total_functions bytes (every member
      // contributes at most (num_children+2)*total_functions bytes: 8 children,
      // the leaf result and the non-standard node) -- not
      // the exact sizes needed this launch -- so the slot's device buffers
      // are each allocated once, on first use, and never resized after that.
      const size_type max_sparsity_bytes =
          (num_children + 2) * static_cast<size_type>(registry.get_max_batch_size()) * total_functions;
      auto& slot = pool.acquire(registry.get_max_batch_size(), registry.get_max_batch_size() + 1, max_sparsity_bytes);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.extra_dsts.reserve((num_children + 2) * nb);  // r_arr[0..7] + result + ns destination per member
      slot.extra_srcs.reserve((num_children + 2) * nb);
      slot.extra_sizes.reserve((num_children + 2) * nb);

      // structural N: taken from the result, not the node -- the node is
      // empty (dim(0) == 0) whenever it only exists via from_parent, which
      // would size this member's sparsity copies and kernel scan to zero
      // while its n_nonzero (the union incl. from_parent) is not. The result
      // is always allocated with N functions, except in make_nonstandard,
      // which allocates the non-standard node with N functions instead.
      auto structural_n = [&](std::size_t m) {
        const auto& result = batch[m].template get<6>();
        const auto& ns = batch[m].template get<9>();
        return static_cast<size_type>(result.empty() ? ns.coeffs().dim(0) : result.coeffs().dim(0));
      };
      // number of outputs whose sparsity is scattered: the children, and the result and ns if allocated
      auto num_outputs = [&](std::size_t m) {
        return num_children + (batch[m].template get<6>().empty() ? 0 : 1)
                            + (batch[m].template get<9>().empty() ? 0 : 1);
      };

      // Logical (used) sparsity-byte size for this launch varies (different
      // nodes can have different structural N), unlike the slot's capacity
      // above.
      size_type total_sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        total_sparsity_bytes += num_outputs(m) * structural_n(m);
      }
      slot.sparsity.resize(total_sparsity_bytes);

      size_type sparsity_offset = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        auto& m_key             = batch[m].template get<0>();
        auto& m_node_view       = batch[m].template get<1>();
        // No per-member tmp extraction anymore -- see ReconstructBatchArg's
        // comment: every member's scratch now comes from one shared,
        // occupancy-sized pool instead (ensure_scratch in
        // submit_reconstruct_kernel_batched).
        auto& m_from_parent_view = batch[m].template get<2>();
        auto& m_r_arr           = batch[m].template get<3>();
        auto& m_result_view     = batch[m].template get<4>();
        auto& m_r_arr_tensor    = batch[m].template get<5>(); // real array of 8 r Tensors, for their sparsity
        auto& m_result_tensor   = batch[m].template get<6>(); // real result Tensor
        const size_type m_n_nonzero = batch[m].template get<7>();
        auto& m_ns_view         = batch[m].template get<8>();
        auto& m_ns_tensor       = batch[m].template get<9>(); // real non-standard node, may be empty
        const size_type n = structural_n(m);

#if defined(MRA_CHECK_NORMS)
        // DEBUG: recompute the true device-side union (node_view OR
        // from_parent_view, exactly what find_nth_nonzero_any scans) right
        // here at batch-assembly/kernel-launch time, and compare against
        // m_n_nonzero (the host-computed union this member's tmp buffer and
        // grid were sized from). Guarded against null storage (e.g. root's
        // empty from_parent).
        if (m_node_view.storage() != nullptr && m_from_parent_view.storage() != nullptr) {
          static std::mutex dbg_mtx_leader;
          std::lock_guard<std::mutex> lg(dbg_mtx_leader);
          cudaDeviceSynchronize();
          std::vector<unsigned char> node_bytes(n), fp_bytes(n);
          cudaMemcpy(node_bytes.data(), m_node_view.storage(), n, cudaMemcpyDeviceToHost);
          cudaMemcpy(fp_bytes.data(), m_from_parent_view.storage(), n, cudaMemcpyDeviceToHost);
          size_type union_nz = 0;
          for (size_type i = 0; i < n; ++i) {
            if ((node_bytes[i] & 1) || (fp_bytes[i] & 1)) ++union_nz;
          }
          if (union_nz != m_n_nonzero) {
            std::ostringstream oss;
            oss << "RECONSTRUCT-LEADER MISMATCH key=" << m_key << " n=" << n
                << " m_n_nonzero=" << m_n_nonzero << " union_nz=" << union_nz
                << " node_bytes=[";
            for (size_type i = 0; i < n; ++i) oss << (unsigned)node_bytes[i] << (i+1<n?",":"");
            oss << "] fp_bytes=[";
            for (size_type i = 0; i < n; ++i) oss << (unsigned)fp_bytes[i] << (i+1<n?",":"");
            oss << "]\n";
            std::cout << oss.str() << std::flush;
          }
        }
#endif // MRA_CHECK_NORMS

        auto push_sparsity = [&](const auto& coeffs) {
          sparsity_to_bytes(coeffs.sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset]), n);
          slot.extra_dsts.push_back(const_cast<T*>(coeffs.buffer().device_ptr_on(device)));
          slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
          slot.extra_sizes.push_back(n);
          sparsity_offset += n;
        };
        for (size_type c = 0; c < num_children; ++c) {
          push_sparsity(m_r_arr_tensor[c].coeffs());
        }
        if (!m_result_tensor.empty()) push_sparsity(m_result_tensor.coeffs());
        if (!m_ns_tensor.empty()) push_sparsity(m_ns_tensor.coeffs());

        slot.args.emplace_back(m_key, m_node_view,
                               m_from_parent_view, m_r_arr, m_result_view, m_ns_view,
                               n, batch[m].template get<10>()); // the norms of ns, or nullptr

        slot.offsets[m + 1] = slot.offsets[m] + m_n_nonzero;
      }
      const size_type total_nonzero = slot.offsets[nb];
      submit_reconstruct_kernel_batched<T, NDIM>(pool, slot, total_nonzero, K, accumulate_NS, hg,
                                                  ttg::device::current_stream());
    }

    /** sparsity bytes in host memory, copied to the start of a device buffer with a batch */
    struct ReconstructSparsityPush {
      void* dst;
      const void* src;
      size_type size;
    };

    /**
     * What a task of make_nonstandard_2level passes through coop(): its launches, step 1
     * (at the task's key) first, then step 2 (one per child with a launch), and the
     * sparsity bytes of the outputs, which must be on the device before step 1 runs.
     */
    template <typename T, Dimension NDIM>
    struct Reconstruct2BatchMember {
      std::vector<Reconstruct2Launch<T, NDIM>> launches;
      std::vector<ReconstructSparsityPush> sparsity;
    };

    /**
     * The batched launches of make_nonstandard_2level, called by every member of a batch
     * with the batch_view returned by its `co_await ttg::device::coop<Key<NDIM>>(key,
     * member)`; the leader submits the batch. One grouped copy carries the arguments of
     * both steps and the sparsity bytes; then reconstruct_kernel_batched runs twice, over
     * the first launch of every member (step 1) and over the others (step 2), which read
     * the scaling coefficients step 1 wrote.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_nonstandard_2level_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<ReconstructBatchArg<T, NDIM>>& registry,
      size_type K,
      const concepts::TensorView<2> auto& hg)
    {
      using arg_t = ReconstructBatchArg<T, NDIM>;
      using member_t = Reconstruct2BatchMember<T, NDIM>;
      using launch_t = Reconstruct2Launch<T, NDIM>;
      if (!batch.is_leader()) return;
      BatchRange batch_range("nonstandard_2level", batch.size());

      const std::size_t nb = batch.size();
      auto member = [&](std::size_t m) -> const member_t& { return batch[m].template get<1>(); };
      size_type n2 = 0, sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        n2 += member(m).launches.size() - 1;
        for (const auto& p : member(m).sparsity) sparsity_bytes += p.size;
      }
      const size_type num_args = nb + n2;

      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      auto& slot = pool.acquire(num_args, num_args + 2, sparsity_bytes);
      slot.args.clear();
      slot.offsets.clear();
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.sparsity.resize(sparsity_bytes);

      auto add_arg = [&](const launch_t& l) {
        slot.args.emplace_back(l.key, l.node, l.from_parent, l.r_arr, SparseTensorView<T, NDIM+1>{}, l.ns, l.n,
                               l.ns_norms);
        slot.offsets.push_back(slot.offsets.back() + l.n_nonzero);
      };
      /* step 1, with the sparsity of every member */
      size_type sparsity_offset = 0;
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        for (const auto& p : member(m).sparsity) {
          std::memcpy(&slot.sparsity[sparsity_offset], p.src, p.size);
          slot.extra_dsts.push_back(p.dst);
          slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
          slot.extra_sizes.push_back(p.size);
          sparsity_offset += p.size;
        }
        add_arg(member(m).launches[0]);
      }
      const size_type total1 = slot.offsets.back();
      /* step 2 */
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        for (std::size_t i = 1; i < member(m).launches.size(); ++i) add_arg(member(m).launches[i]);
      }
      const size_type total2 = slot.offsets.back();

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, num_args, slot.offsets.size(), pool.device_id, stream);
      launch_reconstruct_kernel_batched<T, NDIM>(pool, slot, slot.dev_args, slot.dev_offsets,
                                                 static_cast<size_type>(nb), total1, K, false, hg, stream);
      if (total2 > 0) {
        launch_reconstruct_kernel_batched<T, NDIM>(pool, slot, slot.dev_args + nb, slot.dev_offsets + nb + 1, n2,
                                                   total2, K, false, hg, stream);
      }
      pool.mark_submitted(slot, stream);
    }

    /**
     * submit_reconstruct_batch_leader for members that packed their own records (one
     * argument each, launch group 0, see mra/misc/packed_member.h), called with the
     * batch_view of `co_await ttg::device::coop<Key<NDIM>>(key, ref)`.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    PackedRecords submit_reconstruct_packed_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<ReconstructBatchArg<T, NDIM>>& registry,
      size_type K,
      bool accumulate_NS,
      const concepts::TensorView<2> auto& hg)
    {
      using arg_t = ReconstructBatchArg<T, NDIM>;
      if (!batch.is_leader()) return {};
      BatchRange batch_range("reconstruct", batch.size());
      auto& pool = registry.get(ttg::device::current_device());
      return submit_packed_batch<arg_t, 1>(batch, pool, [&](const PackedBatch& b, auto& slot, ttg::device::Stream stream) {
        launch_reconstruct_kernel_batched<T, NDIM>(pool, slot, reinterpret_cast<arg_t*>(b.args[0]), b.offsets[0],
                                                   b.num_args[0], b.total_items[0], K, accumulate_NS, hg, stream);
      });
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
  /* explicit declaration */
  extern template
  void submit_reconstruct_kernel<double, 3>(
    const Key<3>& key,
    size_type N,
    size_type n_nonzero,
    size_type K,
    bool accumulate_NS,
    const SparseTensorView<double, 3+1>& node,
    const SparseTensorView<double, 2>& hg,
    const SparseTensorView<double, 3+1>& from_parent,
    const std::array<SparseTensorView<double, 3+1>, mra::Key<3>::num_children()>& r_arr,
    SparseTensorView<double, 3+1>& result,
    SparseTensorView<double, 3+1>& ns,
    double* tmp,
    ttg::device::Stream stream);
#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra

#endif // MRA_KERNELS_RECONSTRUCT_H
