#ifndef MRA_KERNELS_COMPRESS_H
#define MRA_KERNELS_COMPRESS_H

#include <array>
#include <cstring>
#include <vector>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mra/ops/functions.h"
#include "mra/kernels/transform.h"
#include "mra/ops/functions.h"
#include "mra/misc/device_batch_pool.h"
#include "mra/misc/packed_member.h"
#include "mra/tensor/sparsitymanager.h"
#include "mra/misc/key.h"
#include "mra/misc/maxk.h"
#include "mra/misc/integer.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/child_slice.h"

/**
 * Compress kernels
 */

namespace mra {

  template<mra::Dimension NDIM>
  SCOPE size_type compress_tmp_size(size_type K) {
    const size_type TWOK2NDIM = std::pow(2*K,NDIM);
    return (2*TWOK2NDIM); // s & workspace
  }

  namespace detail {

    template<typename T, Dimension NDIM, typename PT, typename DT, typename HgtT, typename ST, typename InViewsT,
             typename NST>
    DEVSCOPE void compress_kernel_impl(
      Key<NDIM> key,
      size_type K,
      bool is_ns,
      PT& p,
      DT& d,
      const HgtT& hgT,
      ST& s,
      T* workspace,
      T* d_sumsq,
      const InViewsT& in_views,
      const NST& ns)
    {

      for (int i = 0; i < Key<NDIM>::num_children(); ++i) {
        auto child_slice = get_child_slice<NDIM>(key, K, i);
        const auto& in = in_views[i];
        s(child_slice) = in;
      }

      transform(s, hgT, d, workspace);

      // compressing from non-standard form: add this node's own [s|d] block, whose
      // scaling part then travels up with the children's (see make_compress_from_ns)
      if (!ns.empty()) {
        d += ns;
      }

      auto child_slice = get_child_slice<NDIM>(key, K, 0);
      if (!p.empty()) {
        p = d(child_slice);
      }

      if (key.level() > 0 && !is_ns) d(child_slice) = 0.0;

      sumabssq(d, d_sumsq);
    }

    /**
     * Does the actual per-fnid setup work (finding fnid, rebinding
     * s/node/p/d/block_in_views to this function's slice of the batch), on
     * behalf of the team lead only. Deliberately factored into its own
     * function -- called from inside `if (is_team_lead()) { ... }`
     * in compress_process_one below -- rather than inlined there directly:
     * see reconstruct_process_one_leader's comment in
     * mra/kernels/reconstruct.h for the full story (nvcc was observed to
     * miscompile the surrounding if(is_team_lead()){...} SYNCTHREADS()
     * pattern when this body was inlined, corrupting SHARED state -- here,
     * `p` reading back wrong after the barrier -- for every thread including
     * the one that did the writing; a real function-call boundary sidesteps
     * whatever register-liveness/name-hiding confusion the inlined form was
     * hitting).
     *
     * Every parameter that would naturally be an abbreviated
     * `concepts::TensorView<...> auto&` is instead spelled out as its own
     * named template parameter (NodeInT, PInT, ...), deduced from the call
     * site exactly as an abbreviated-auto parameter would be -- confirmed
     * load-bearing for the analogous reconstruct_process_one_leader, not
     * stylistic: this shape (explicit template parameters T, NDIM mixed with
     * many abbreviated-auto parameters) is what crashes nvcc 12.9/13.0's
     * front end outright with "internal error: assertion failed ... in
     * check_name_hiding_by_template_parameters".
     */
    template<typename T, Dimension NDIM, typename NodeInT, typename PInT, typename ResultInT, typename InViewsT,
             typename NSInT, typename ST, typename BlockInViewsT, typename NodeT, typename PT, typename DT, typename NST>
    DEVSCOPE void compress_process_one_leader(
      const NodeInT& node_in,
      PInT& p_in,
      ResultInT& result_in,
      const InViewsT& in_views,
      const NSInT& ns_in,
      T* tmp,
      size_type K,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      ST& s,
      T*& workspace,
      BlockInViewsT& block_in_views,
      NodeT& node,
      PT& p,
      DT& d,
      NST& ns,
      size_type found_fnid,
      size_type& fnid)
    {
      const size_type TWOK2NDIM = std::pow(2*K,NDIM);
      fnid = found_fnid;
      T* block_tmp = &tmp[tmp_slot*compress_tmp_size<NDIM>(K)];
      s = DenseTensorView<T, NDIM>(&block_tmp[0], DynamicDimensions<NDIM>(2*K, 2*K, 2*K));
      workspace = &block_tmp[TWOK2NDIM];
      for (int i = 0; i < Key<NDIM>::num_children(); ++i) {
        if (in_views[i].is_zero(fnid)) {
          block_in_views[i] = DenseTensorView<const T, NDIM>(); // dummy view since compress_kernel_impl expects a non-const view for all children
        } else {
          block_in_views[i] = in_views[i](fnid);
        }
      }
      p = p_in(fnid);
      if (!result_in.is_zero(fnid)) {
        d = result_in(fnid);
      }
      node = node_in(fnid);
      if (!ns_in.is_zero(fnid)) {
        ns = ns_in(fnid);
      } else {
        ns = DenseTensorView<const T, NDIM>(); // no non-standard input for this function
      }
    }

    /**
     * Processes one function of one node: the per-block body shared by both
     * the unbatched compress_kernel below and compress_kernel_batched further
     * down -- there is exactly one copy of this logic to maintain instead of
     * two near-identical grid-stride loops. tmp/d_sumsq are this member's own
     * base pointers (i.e. already offset to this node, not indexed by a global
     * block id) -- the per-tmp_pos offset into tmp is computed here. `fnid`
     * (the real, sparse function index) is found by the team lead alone, via
     * an on-device scan of p_in's own sparsity (already device-resident, no
     * separate host-built index list/transfer needed), and shared with the
     * rest of the block via a SHARED variable.
     */
#if defined(HAVE_DEVICE_ARCH)
    /**
     * compress_process_one for NDIM == 3 on the device. There is no team-lead
     * setup phase: every warp finds the function id and forms the views
     * itself (their loads are broadcasts), so all warps start working at
     * once. The gather of the children into s and the post-transform pass
     * (adding ns, extracting p, zeroing the scaling block, sum of squares)
     * are one loop each, with K known at compile time if KT is an Int<K>.
     */
    template<typename T, Dimension NDIM, typename KT, typename NodeInT, typename PInT, typename ResultInT,
             typename HgtT, typename InViewsT, typename NSInT>
    DEVSCOPE void compress_process_one_flat(
      Key<NDIM> key,
      KT Kc,
      bool is_ns,
      const NodeInT& node_in,
      PInT& p_in,
      ResultInT& result_in,
      const HgtT& hgT,
      T* tmp,
      T* d_sumsq,
      const InViewsT& in_views,
      const NSInT& ns_in,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      const unsigned char* child_kept,
      T trunc_tol)
    {
      static_assert(NDIM == 3, "compress_process_one_flat is written for NDIM == 3");
      constexpr int num_children = Key<NDIM>::num_children();
      const size_type K = Kc;
      const size_type K2 = K*K, K3 = K2*K;
      const size_type TK = 2*K, TK2 = TK*TK, TK3 = TK2*TK;
      const size_type tid = thread_id(), nthreads = block_size();

      /* p_in has exactly as many non-zero entries as positions, so this finds a valid id */
      const size_type fnid = find_nth_nonzero_warp(N, tmp_pos, p_in);

      /* The data pointers of fnid's blocks (nullptr where zero): lane c < 8
       * resolves child c, lanes 8..11 d, p, node and ns, then they are
       * broadcast. Each one takes a few dependent loads (view, sparsity),
       * which this overlaps instead of running them one after another. */
      enum : unsigned { L_D = num_children, L_P, L_NODE, L_NS, L_COUNT };
      auto resolve = [&](unsigned idx) -> const T* {
        using ViewT = std::decay_t<decltype(in_views[0])>;
        if constexpr (std::is_same_v<ViewT, NodeInT> && std::is_same_v<ViewT, PInT> &&
                      std::is_same_v<ViewT, ResultInT> && std::is_same_v<ViewT, NSInT>) {
          /* one code path for all lanes */
          const ViewT* v = (idx < L_D)     ? &in_views[idx]
                         : (idx == L_D)    ? &result_in
                         : (idx == L_P)    ? &p_in
                         : (idx == L_NODE) ? &node_in : &ns_in;
          return (*v)(fnid).data(); // the const subview has nullptr data where zero
        } else {
          if (idx < L_D)     return in_views[idx](fnid).data();
          if (idx == L_D)    return std::as_const(result_in)(fnid).data();
          if (idx == L_P)    return std::as_const(p_in)(fnid).data();
          if (idx == L_NODE) return node_in(fnid).data();
          return ns_in(fnid).data();
        }
      };
      const ScanWarp sw;
      const bool lanes_suffice = sw.nlanes >= L_COUNT; // uniform within the warp
      const T* mine = (lanes_suffice && sw.lane < L_COUNT) ? resolve(sw.lane) : nullptr;
      auto bcast = [&](unsigned src) -> const T* {
        if (!lanes_suffice) return resolve(src);
        auto v = reinterpret_cast<unsigned long long>(mine);
#if defined(__CUDA_ARCH__)
        v = __shfl_sync((sw.nlanes >= 32) ? 0xffffffffu : ((1u << sw.nlanes) - 1), v, src);
#else
        v = __shfl(v, src);
#endif
        return reinterpret_cast<const T*>(v);
      };
      const T* child[num_children];
      #pragma unroll
      for (int c = 0; c < num_children; ++c) child[c] = bcast(c);
      T* d = const_cast<T*>(bcast(L_D));
      T* p = const_cast<T*>(bcast(L_P));
      const T* node = bcast(L_NODE);
      const T* ns = bcast(L_NS);

      if (d == nullptr) {
        /* output is zero: pass the input through to p */
        for (size_type i = tid; i < K3; i += nthreads) {
          p[i] = (node != nullptr) ? node[i] : T(0);
        }
        if (tid == 0) d_sumsq[tmp_pos] = 0.0;
        SYNCTHREADS();
        return;
      }

      T* s = &tmp[tmp_slot*compress_tmp_size<NDIM>(K)];
      T* workspace = s + TK3;

      /* s = the children's blocks, child c at offset K*(bit d of c) in dimension d */
      for (size_type e = tid; e < K3; e += nthreads) {
        const size_type i = e / K2, j = (e / K) % K, k = e % K;
        T v[num_children];
        #pragma unroll
        for (int c = 0; c < num_children; ++c) {
          v[c] = (child[c] != nullptr) ? child[c][e] : T(0);
        }
        #pragma unroll
        for (int c = 0; c < num_children; ++c) {
          s[((i + ((c & 1) ? K : 0))*TK + j + ((c & 2) ? K : 0))*TK + k + ((c & 4) ? K : 0)] = v[c];
        }
      }
      SYNCTHREADS();

      {
        DenseTensorView<T, NDIM> sv(s, TK, TK, TK);
        DenseTensorView<T, NDIM> dv(d, TK, TK, TK);
        transform(sv, hgT, dv, workspace); // synchronizes
      }

      /* d += ns; p = d[0:K,0:K,0:K]; that block is then zeroed except at
       * level 0 or when compressing from non-standard form; norm of d */
      const bool zero_s = key.level() > 0 && !is_ns;
      T sumsq = 0;
      for (size_type e = tid; e < TK3; e += nthreads) {
        const size_type i = e / TK2, j = (e / TK) % TK, k = e % TK;
        T v = d[e];
        bool write = false;
        if (ns != nullptr) {
          v += ns[e];
          write = true;
        }
        if (i < K && j < K && k < K) {
          p[(i*K + j)*K + k] = v;
          if (zero_s) {
            v = T(0);
            write = true;
          }
        }
        if (write) d[e] = v;
        sumsq += v*v;
      }
      reduce_block(sumsq, &d_sumsq[tmp_pos], std::min(TK3, nthreads));

      /* in-line truncation, see compress_process_one */
      if (is_team_lead()) {
        if (key.level() > 1 && d_sumsq[tmp_pos] < trunc_tol*trunc_tol) {
          bool any_child_kept = false;
          for (size_type c = 0; c < num_children; ++c) {
            if (child_kept[c*N + fnid] != 0) {
              any_child_kept = true;
            }
          }
          if (!any_child_kept) {
            result_in.set_zero(fnid);
          }
        }
      }
    }
#endif // HAVE_DEVICE_ARCH

    template<typename T, Dimension NDIM, typename KT, typename NodeInT, typename PInT, typename ResultInT, typename HgtT,
             typename InViewsT, typename NSInT>
    DEVSCOPE void compress_process_one(
      Key<NDIM> key,
      KT Kc,
      bool is_ns,
      const NodeInT& node_in,
      PInT& p_in,
      ResultInT& result_in,
      const HgtT& hgT,
      T* tmp,
      T* d_sumsq,
      const InViewsT& in_views,
      const NSInT& ns_in,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      const unsigned char* child_kept,
      T trunc_tol)
    {
#if defined(HAVE_DEVICE_ARCH)
      if constexpr (NDIM == 3) {
        compress_process_one_flat<T, NDIM>(key, Kc, is_ns, node_in, p_in, result_in, hgT, tmp, d_sumsq,
                                           in_views, ns_in, N, tmp_pos, tmp_slot, child_kept, trunc_tol);
        return;
      }
#endif // HAVE_DEVICE_ARCH
      const size_type K = Kc;
      SHARED std::array<decltype(in_views[0](0)), Key<NDIM>::num_children()> block_in_views;
      SHARED T* workspace;
      SHARED DenseTensorView<const T, NDIM> node, ns;
      SHARED DenseTensorView<T, NDIM> s, p, d;
      SHARED size_type fnid;

      // The function id of this position, searched for by the first warp.
      // p_in has exactly n_nonzero non-zero entries (that's how tmp_pos's
      // range was sized), so this always finds a valid function id.
      size_type found_fnid = N;
#ifdef HAVE_DEVICE_ARCH
      if (thread_id() < MRA_WARP_SIZE)
#endif
      {
        found_fnid = find_nth_nonzero_warp(N, tmp_pos, p_in);
      }
      if (is_team_lead()) {
        compress_process_one_leader<T, NDIM>(node_in, p_in, result_in, in_views, ns_in, tmp, K, N, tmp_pos, tmp_slot,
                                              s, workspace, block_in_views, node, p, d, ns, found_fnid, fnid);
      }
      SYNCTHREADS();
      assert(!p.empty());
      if (result_in.is_zero(fnid) && !p_in.is_zero(fnid)) {
        p = node; // pass through the input to the output
        d_sumsq[tmp_pos] = 0.0;
        // std::cout << "COMPRESS " << key << " pass through fnid " << fnid << " because result is zero but p is not zero" << std::endl;
        return; // output is zero so skip computation and leave it zero
      }
      assert(!result_in.is_zero(fnid) && !p_in.is_zero(fnid) && "expected result_in and p_in to be non-zero!");
      compress_kernel_impl(key, K, is_ns, p, d, hgT, s, workspace,
                           &d_sumsq[tmp_pos], block_in_views, ns);

      /**
       * Optional in-line truncation, decided right here where d_sumsq[tmp_pos]
       * was just computed -- mirrors truncate_process_one's decision exactly
       * (mra/kernels/truncate.h: own norm below tol AND no child still holds
       * coefficients for this function), but writes result_in's sparsity bit
       * directly on-device instead of needing a second host->device transfer
       * after the fact. trunc_tol is 0 when truncation is disabled, which
       * makes the comparison below always false (d_sumsq is a sum of
       * squares, never negative), so no separate enable flag is needed.
       * mra/tasks/compress.h's do_compress mirrors this same decision on the
       * host side, from the identical, already-resolved inputs, purely to
       * keep its own host-side sparsity bookkeeping in sync -- no data needs
       * to flow back from this decision.
       *
       * child_kept is a single packed [num_children x N] byte buffer
       * (child-major: child c's row is child_kept[c*N .. c*N+N), 1 = kept),
       * built on the host from the 8 children's KeptInfo vectors -- by
       * do_compress for the unbatched path, or by the batch leader into the
       * slot's grouped H2D transfer (see submit_compress_batch_leader). A
       * structurally-absent child (a true leaf) has its row filled with
       * zeros there, which reads as "not kept" below.
       */
      if (is_team_lead()) {
        if (key.level() > 1 && d_sumsq[tmp_pos] < trunc_tol*trunc_tol) {
          bool any_child_kept = false;
          for (size_type c = 0; c < Key<NDIM>::num_children(); ++c) {
            if (child_kept[c*N + fnid] != 0) {
              any_child_kept = true;
            }
          }
          if (!any_child_kept) {
            result_in.set_zero(fnid);
          }
        }
      }
    }

#if defined(MRA_CHECK_NORMS)
    /**
     * Debug-only, launched as its OWN kernel (grid of 1 block) immediately
     * before compress_kernel below, on the same stream -- NOT inlined into
     * compress_kernel itself. Putting this check in block 0 of
     * compress_kernel would race against every other block's call into
     * compress_process_one/find_nth_nonzero in that SAME launch: CUDA gives
     * no ordering guarantee between concurrently-running blocks, so if some
     * other block hits find_nth_nonzero's assert first, the whole context
     * aborts immediately and this check's THROWF (even if it also would have
     * fired) never gets to print -- device printf buffers are not flushed on
     * an abort. A separate, prior kernel on the same stream sidesteps this
     * entirely: stream ordering guarantees it runs (and, if it traps,
     * finishes aborting) to completion before compress_kernel ever starts.
     *
     * n_nonzero was computed host-side (mra/tasks/compress.h's `sparsity`,
     * = nonzero_if_any(result, in)) and sizes compress_kernel's grid/tmp
     * buffer; the non-batched path scatters that same sparsity into p_in's
     * device bitfield via SparsityManager::populate_device_sparsity
     * (mra/tensor/sparsitymanager.h) rather than the from-scratch scatter
     * kernel the batched path uses -- cross-check the two still agree, and
     * that result_in (documented as a subset of p_in's coverage) doesn't
     * need data outside it.
     */
    template<typename T, Dimension NDIM, typename PInT, typename ResultInT>
    GLOBALSCOPE void compress_verify_sparsity_kernel(
      Key<NDIM> key,
      size_type N,
      size_type n_nonzero,
      PInT p_in,
      ResultInT result_in)
    {
      if (is_team_lead()) {
        const size_type actual = count_union_nonzero(N, p_in);
        if (actual != n_nonzero) {
          THROWF("compress_kernel: n_nonzero mismatch at level %d: host=%llu device=%llu (N=%llu)\n",
                 (int)key.level(), (unsigned long long)n_nonzero, (unsigned long long)actual, (unsigned long long)N);
        }
        const size_type bad_result = find_nonzero_not_in_union(N, result_in, p_in);
        if (bad_result != N) {
          THROWF("compress_kernel: result_in non-zero at fnid=%llu (level %d) outside p_in's "
                 "coverage -- that position is never visited by this launch\n",
                 (unsigned long long)bad_result, (int)key.level());
        }
      }
    }
#endif // MRA_CHECK_NORMS

    template<typename T, Dimension NDIM, typename KT, typename NodeInT, typename PInT, typename ResultInT, typename HgtT,
             typename InViewsT, typename NSInT>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void compress_kernel(
      Key<NDIM> key,
      size_type N,
      size_type n_nonzero,
      KT K,
      bool is_ns,
      const NodeInT node_in,
      PInT p_in,
      ResultInT result_in,
      const HgtT hgT,
      T* tmp,
      T* d_sumsq,
      const InViewsT in_views,
      const NSInT ns_in,
      const unsigned char* child_kept,
      T trunc_tol)
    {
      for (size_type pos = blockIdx.x; pos < n_nonzero; pos += gridDim.x) {
        compress_process_one<T, NDIM>(key, K, is_ns, node_in, p_in, result_in, hgT,
                                      tmp, d_sumsq, in_views, ns_in, N, pos, pos, child_kept, trunc_tol);
      }
    }
  } // namespace detail

  template<typename T, Dimension NDIM, typename InViewT, typename PViewT, typename ResultViewT, typename HgtViewT, typename InViewsT>
  void submit_compress_kernel(
    const Key<NDIM>& key,
    size_type N,
    size_type n_nonzero,
    size_type K,
    bool is_ns,
    const InViewT& in_view,
    PViewT& p_view,
    ResultViewT& result_view,
    const HgtViewT& hgT_view,
    T* tmp,
    T* d_sumsq,
    const InViewsT& in_views,
    const InViewT& ns_view,
    const unsigned char* child_kept,
    T trunc_tol,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
#if defined(MRA_CHECK_NORMS)
    // Separate, prior kernel on the same stream -- see
    // compress_verify_sparsity_kernel's comment for why this must not be
    // inlined into compress_kernel itself (a same-launch race against
    // find_nth_nonzero's assert in other blocks would let this check's own
    // diagnostic go unprinted).
    CALL_KERNEL((detail::compress_verify_sparsity_kernel<T, NDIM>), 1, 32, 0, stream,
                (key, N, n_nonzero, p_view, result_view));
    checkSubmit();
#endif // MRA_CHECK_NORMS

    /* nothing to compute (no function with coefficients here): a launch of no blocks is invalid */
    if (n_nonzero == 0) return;

    Dim3 thread_dims = max_thread_dims(2*K);

    auto smem_size = transform_shmem_size<T, NDIM>(2*K);
    dispatch_k(K, [&](auto Kc) {
      CALL_KERNEL((detail::compress_kernel<T, NDIM>), n_nonzero, thread_dims, smem_size, stream,
        (key, N, n_nonzero, Kc, is_ns, in_view, p_view, result_view, hgT_view, tmp, d_sumsq, in_views, ns_view,
         child_kept, trunc_tol));
    });
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the compress kernel, used by ttg::device::coop()/
   * TT::set_batch_matcher() in mra/tasks/compress.h. Batching is unrestricted
   * (any level, any position): unlike convolution's per-displacement operator
   * data, compress's only "operator data" is hgT -- a single two-scale filter
   * matrix from FunctionData that is bitwise identical for every node
   * regardless of level or position (see mra/misc/functiondata.h). K/is_ns/hgT
   * are therefore true batch-wide kernel parameters, same as K/fac for
   * convolution; only the per-node views/scratch/child-views and `key` (needed
   * for compress_kernel_impl's `key.level() > 0` check) travel per member.
   */
  namespace detail {

    /**
     * Per-member argument bundle for compress_kernel_batched. key is carried
     * (unlike convolution's batched path, which could drop it to a dummy
     * value) because compress_kernel_impl reads key.level() to decide whether
     * to zero the scaling-coefficient block -- that really does vary member
     * to member once level is no longer a matching constraint.
     */
    template <typename T, Dimension NDIM>
    using CompressBatchArg = std::tuple<
      Key<NDIM>,                                                          // key
      SparseTensorView<T, NDIM+1>,                                        // node_in ("in": this node's own coeffs)
      SparseTensorView<T, NDIM+1>,                                        // p_in (parent-injection output)
      SparseTensorView<T, NDIM+1>,                                        // result_in (wavelet/d output)
      // No per-member tmp field anymore: every member's transform workspace
      // comes out of one shared, occupancy-sized pool instead (see
      // GroupedBatchPool::ensure_scratch / submit_compress_kernel_batched),
      // indexed by blockIdx.x rather than this member's own local position.
      // d_sumsq stays per-member (sized to this member's own n_nonzero,
      // indexed by local_pos): unlike tmp, the host side reads every compact
      // position's value back after the kernel where the node may truncate
      // (do_compress in mra/tasks/compress.h, to mirror the truncation
      // decision), so it can't be shrunk to occupancy-many slots.
      T*,                                                                 // d_sumsq: this member's own scratch base, sized to its own n_nonzero, indexed by local_pos
      std::array<SparseTensorView<T, NDIM+1>, Key<NDIM>::num_children()>, // in_views (the 8 children)
      size_type,                                                         // n: this member's structural function count N -- used both to size the sparsity-byte span below AND as the scan bound for find_nth_nonzero
      // No sparsity_offset field anymore: sparsity scatter is done as part
      // of the H2D transfer itself now (see
      // submit_compress_batch_leader/submit_grouped_copy's comments), not by
      // a device kernel reading an offset out of this struct.
      size_type,                                                         // child_kept_offset: byte offset of this member's packed [num_children x n] "kept" bytes (child-major, see compress_process_one) into the slot's staged source bytes (slot.dev_src); no_child_kept if this member cannot truncate
      T,                                                                 // trunc_tol: this member's own truncate_tol(key, ...); 0 when truncation is disabled
      SparseTensorView<T, NDIM+1>,                                       // ns_in: this node's own non-standard coeffs (make_compress_from_ns), empty otherwise
      size_type                                                          // kept_out_offset: byte offset into slot.dev_src where the kernel writes whether each function of the result is kept (1) or not (0), after truncation, for a later launch reading it as child_kept (make_compress_combined with two levels); no_child_kept if not written
    >;

    /* Named indices into CompressBatchArg, so callers don't sprinkle magic
     * std::get<N> numbers across the kernel, submit function, and marshaling loop. */
    struct CompressBatchArgIdx {
      static constexpr std::size_t key             = 0;
      static constexpr std::size_t node_in         = 1;
      static constexpr std::size_t p_in            = 2;
      static constexpr std::size_t result_in       = 3;
      static constexpr std::size_t d_sumsq         = 4;
      static constexpr std::size_t in_views        = 5;
      static constexpr std::size_t n               = 6;
      static constexpr std::size_t child_kept_offset = 7;
      static constexpr std::size_t trunc_tol       = 8;
      static constexpr std::size_t ns_in           = 9;
      static constexpr std::size_t kept_out_offset = 10;
    };

    /* CompressBatchArg's child_kept_offset for a member that cannot truncate */
    inline constexpr size_type no_child_kept = ~size_type(0);

    /**
     * One combined launch covering every non-zero function across all
     * members of the batch, flattened into a single 1D grid of size
     * total_nonzero (the sum, across members, of each member's own
     * n_nonzero) -- no padding blocks for members with fewer functions than
     * others, no blocks wasted on functions already known to be zero.
     * member_offsets (size num_members+1) names, for a given global grid
     * position, which member a block belongs to and that member's own
     * compact local position (find_member_for_pos, an O(num_members) scan --
     * cheap since num_members is small); compress_process_one's team lead
     * then turns that local position into a real function id via an
     * on-device scan of that member's own p_in sparsity (find_nth_nonzero).
     * So no per-function index list needs to travel with the batch at all --
     * only the tiny per-member offsets array. This makes
     * compress_kernel_batched a thin wrapper: look up one work item and hand
     * off to the exact same per-(node, function) body compress_kernel itself
     * uses (compress_process_one, defined above with compress_kernel_impl).
     */
    template<typename T, Dimension NDIM, typename HgtT, typename KT>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void compress_kernel_batched(
      CompressBatchArg<T, NDIM>* args,        // device ptr, size == num_members
      const size_type* member_offsets,        // device ptr, size == num_members+1
      size_type num_members,
      size_type total_nonzero,
      T* shared_tmp,                          // one shared, occupancy-sized scratch pool for
                                               // the whole launch -- indexed by blockIdx.x, not
                                               // per-member (see GroupedBatchPool::ensure_scratch).
                                               // d_sumsq stays per-member (CompressBatchArg's own
                                               // idx::d_sumsq field) since the host may read every
                                               // compact position back afterward -- see its comment.
      const unsigned char* kept_base,         // device copy of the slot's staged source bytes (slot.dev_src),
                                               // which every member's child_kept_offset indexes into
      KT K,
      bool is_ns,
      const HgtT hgT)
    {
      using idx = CompressBatchArgIdx;

      for (size_type pos = blockIdx.x; pos < total_nonzero; pos += gridDim.x) {
        /* every warp looks up its member itself, no barrier needed */
        size_type local_pos;
        const size_type member = find_member_for_pos_warp(member_offsets, num_members, pos, &local_pos);
        auto& arg = args[member];
        const size_type member_N = std::get<idx::n>(arg);
        const size_type kept_offset = std::get<idx::child_kept_offset>(arg);
        const unsigned char* child_kept = kept_offset == no_child_kept ? nullptr : kept_base + kept_offset;

        compress_process_one<T, NDIM>(std::get<idx::key>(arg), K, is_ns,
                                      std::get<idx::node_in>(arg), std::get<idx::p_in>(arg),
                                      std::get<idx::result_in>(arg), hgT,
                                      shared_tmp, std::get<idx::d_sumsq>(arg),
                                      std::get<idx::in_views>(arg), std::get<idx::ns_in>(arg),
                                      member_N, local_pos, blockIdx.x,
                                      child_kept, std::get<idx::trunc_tol>(arg));
        /* whether the function is kept, for a later launch (see kept_out_offset); the team
         * lead decided the truncation above */
        const size_type kept_out = std::get<idx::kept_out_offset>(arg);
#if defined(HAVE_DEVICE_ARCH)
        const bool first_warp = thread_id() < MRA_WARP_SIZE;
#else
        constexpr bool first_warp = true;
#endif
        if (kept_out != no_child_kept && first_warp) {
          const size_type fnid = find_nth_nonzero_warp(member_N, local_pos, std::get<idx::p_in>(arg));
          if (is_team_lead()) {
            const_cast<unsigned char*>(kept_base)[kept_out + fnid] = std::get<idx::result_in>(arg).is_zero(fnid) ? 0 : 1;
          }
        }
      }
    }

  } // namespace detail

  namespace detail {
    /**
     * One launch of compress_kernel_batched over num_members members (args and
     * member_offsets on the device, after the slot's grouped copy), with the slot's
     * occupancy-sized scratch. Launches on the same stream may share the slot: they run
     * one after the other.
     */
    template<typename T, Dimension NDIM, typename HgtT>
    void launch_compress_kernel_batched(
      GroupedBatchPool<CompressBatchArg<T, NDIM>>& pool,
      typename GroupedBatchPool<CompressBatchArg<T, NDIM>>::slot_t& slot,
      CompressBatchArg<T, NDIM>* args,
      const size_type* member_offsets,
      size_type num_members,
      size_type total_nonzero,
      size_type K,
      bool is_ns,
      const HgtT& hgT,
      ttg::device::Stream stream,
      const unsigned char* kept_base = nullptr)  // base of the members' child_kept_offset, slot.dev_src if null
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      if (kept_base == nullptr) kept_base = slot.dev_src;
      Dim3 thread_dims = max_thread_dims(2*K);
      auto smem_size = transform_shmem_size<T, NDIM>(2*K);
      const int threads = static_cast<int>(thread_dims.x) * static_cast<int>(thread_dims.y) * static_cast<int>(thread_dims.z);

      // total_nonzero can run into the thousands for a large batch, far beyond
      // what the device can run concurrently -- cap the grid at actual
      // occupancy and let compress_kernel_batched's own grid-stride loop (see
      // its comment) pick up the rest, rather than submitting one
      // immediately-resident block per position.
      // Scratch is sized from grid_cap -- a fixed bound for this kernel/device,
      // independent of total_nonzero -- not from grid_x, so ensure_scratch's
      // first allocation already covers every later launch and never needs to
      // grow (see its comment for why growing it would be unsafe). Only the
      // tmp transform workspace is pooled here -- d_sumsq stays per-member
      // (CompressBatchArg's own field), since the host may read every compact
      // position back afterward (see CompressBatchArg's comment).
      dispatch_k(K, [&](auto Kc) {
        using KT = decltype(Kc);
        size_type grid_cap = detail::kernel_grid_cap(detail::compress_kernel_batched<T, NDIM, HgtT, KT>, threads, smem_size);
        size_type grid_x = std::min<size_type>(total_nonzero, grid_cap);
        T* shared_tmp = pool.template ensure_scratch<T>(slot, static_cast<std::size_t>(grid_cap) * compress_tmp_size<NDIM>(K));

        // a batch of empty nodes (no nonzero function) has nothing to compute, and a launch
        // with an empty grid is invalid
        if (grid_x > 0) {
          CALL_KERNEL((detail::compress_kernel_batched<T, NDIM, HgtT, KT>), grid_x, thread_dims, smem_size, stream,
                      (args, member_offsets, num_members, total_nonzero, shared_tmp, kept_base, Kc, is_ns, hgT));
        }
      });
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS
  } // namespace detail

  /**
   * Batched counterpart of submit_compress_kernel: launches one kernel on
   * behalf of every member already marshaled into slot.args (by the caller,
   * via detail::submit_compress_batch_leader below), sharing only (K, is_ns,
   * hgT) across the whole batch. Grid is 1D over total_nonzero -- see
   * compress_kernel_batched's comment for why. slot.offsets carries the small
   * per-member offsets array (size num_members+1), assembled by
   * submit_compress_batch_leader alongside slot.args and slot.extra_dsts/
   * extra_srcs/extra_sizes (the per-member p_in/result_in scatter
   * destinations -- see submit_grouped_copy's comment) in the same
   * GroupedBatchPool slot -- one event for the whole launch instead of
   * separate ones per region.
   */
  template<typename T, Dimension NDIM, typename HgtT>
  void submit_compress_kernel_batched(
    detail::GroupedBatchPool<detail::CompressBatchArg<T, NDIM>>& pool,
    typename detail::GroupedBatchPool<detail::CompressBatchArg<T, NDIM>>::slot_t& slot,
    size_type total_nonzero,
    size_type K,
    bool is_ns,
    const HgtT& hgT,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    using idx = detail::CompressBatchArgIdx;
    using arg_t = detail::CompressBatchArg<T, NDIM>;
    const size_type num_members = static_cast<size_type>(slot.args.size());

    // Single combined H2D transfer for args/offsets, plus every member's
    // p_in/result_in scatter destination copy -- see submit_grouped_copy.
    detail::submit_grouped_copy<arg_t>(slot, num_members, slot.offsets.size(), pool.device_id, stream);
    detail::launch_compress_kernel_batched<T, NDIM>(pool, slot, slot.dev_args, slot.dev_offsets, num_members,
                                                     total_nonzero, K, is_ns, hgT, stream);
    checkSubmit();

    pool.mark_submitted(slot, stream);
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /**
     * Shared by do_compress in mra/tasks/compress.h: given the batch_view
     * returned by its own `co_await ttg::device::coop<Key<NDIM>>(...)` (which
     * must stay inline in the coroutine -- only the ordinary, non-suspending
     * code below is worth sharing), marshal every member into the current
     * device's pool and submit one combined kernel launch if this task is the
     * batch's leader.
     *
     * Sparsity: each member also passes its own real p/result Tensors
     * (get<7>()/get<8>(), not just their views) through coop(), so this
     * leader can read their RangeSparsityBase-backed sparsity directly (no
     * per-member SparsityManager/MockTensor allocation), stage every
     * member's [p bytes][result bytes] span into the slot's own pinned
     * sparsity region (part of the same GroupedBatchPool slot as slot.args/
     * slot.offsets, not the separate process-wide pool SparsityManager uses
     * for non-batched pushes -- see sparsitymanager.h), and queue two direct
     * copies per member -- from each staged slice straight to that tensor's
     * own device buffer, which coincides exactly with where its inline
     * sparsity bitfield starts (see submit_grouped_copy's comment) -- as
     * entries in slot.extra_dsts/extra_srcs/extra_sizes, which
     * submit_compress_kernel_batched's single submit_grouped_copy call
     * scatters to their final destinations before the compute kernel runs.
     * This is independent of the flattening below:
     * it scatters bytes across the tensor's own full structural N range
     * (needed so is_zero()/is_nonzero() reads on p_in/result_in stay correct
     * for every real function id), not just the compacted non-zero subset.
     *
     * Flattening: each member also passes its own n_nonzero (get<9>())
     * through coop() -- already computed independently of batching,
     * per-member, in mra/tasks/compress.h. The leader turns those into a
     * tiny (num_members+1)-entry offsets array (a running sum of
     * n_nonzero), so the combined kernel can launch exactly total_nonzero
     * blocks and each one can find its member with an O(num_members) scan
     * (find_member_for_pos) instead of indexing a per-function list --
     * see compress_kernel_batched.
     *
     * `total_functions` is the whole FunctionSet's total function count
     * (fixed for this operation's entire run, unlike any single member's own
     * structural N, which varies with key.group()) -- used only to size the
     * sparsity-byte staging pool's first allocation to a fixed upper bound
     * (max_batch_size * 2 * total_functions), so, like the *BatchArg and
     * offsets pools above, it never needs to grow after that.
     *
     * Truncation: each member also passes a pointer to its 8 children's
     * KeptInfo pointers (get<9>(), nullptr where it cannot truncate) and its
     * own truncate_tol(key, ...) (get<10>(), 0 when truncation is disabled)
     * through coop(). The leader packs every member's kept bits as
     * [num_children x n] bytes into slot.sparsity, behind the sparsity bytes,
     * so they ride along in the same single H2D transfer (no per-member
     * buffer or copy); the kernel reads them in place at slot.dev_src +
     * child_kept_offset. compress_process_one can thus decide and apply the
     * truncation drop directly on result_in's device-resident sparsity
     * inside this same combined launch -- no second, per-member
     * host->device sparsity push needed afterward (do_compress mirrors the
     * identical decision on the host side purely to keep its own host-side
     * bookkeeping in sync, from data it already has).
     */
    template <typename T, Dimension NDIM, typename BatchView, typename HgtT>
    void submit_compress_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<CompressBatchArg<T, NDIM>>& registry,
      size_type K,
      bool is_ns,
      const HgtT& hgT,
      size_type total_functions,
      bool truncate)
    {
      if (!batch.is_leader()) return;
      BatchRange batch_range("compress", batch.size());
      constexpr size_type num_children = Key<NDIM>::num_children();

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);

      // Args/offsets regions sized to a fixed upper bound (max_batch_size,
      // +1 for offsets), and the sparsity staging region to
      // (2 [+ num_children])*max_batch_size*total_functions bytes (every
      // member contributes at most 2*total_functions bytes for p and
      // result_in, plus num_children*total_functions kept bytes when
      // truncating) -- not the exact sizes needed this launch -- so the
      // slot's buffers are each allocated once, on first use, and never
      // resized after that.
      const size_type bytes_per_fn = 2 + (truncate ? num_children : 0);
      const size_type max_sparsity_bytes = bytes_per_fn * static_cast<size_type>(registry.get_max_batch_size()) * total_functions;
      auto& slot = pool.acquire(registry.get_max_batch_size(), registry.get_max_batch_size() + 1, max_sparsity_bytes);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.extra_dsts.reserve(2 * nb);  // p_in + result_in destination per member
      slot.extra_srcs.reserve(2 * nb);
      slot.extra_sizes.reserve(2 * nb);

      // Logical (used) sparsity-byte size for this launch varies (different
      // nodes can have different structural N), unlike the slot's capacity
      // above.
      size_type total_sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        const size_type n = static_cast<size_type>(batch[m].template get<3>().dim(0));
        total_sparsity_bytes += (batch[m].template get<9>() != nullptr ? 2 + num_children : 2) * n;
      }
      slot.sparsity.resize(total_sparsity_bytes);

      // With results_via_slot(), every member's sums of squares go to the slot's pinned
      // results region (as scratch, or copied to the member's d_sumsq host memory where it
      // has one, i.e. where the host reads them; see do_compress).
      const bool slot_results = results_via_slot();
      if (slot_results) {
        std::size_t result_bytes = 0;
        for (std::size_t m = 0; m < nb; ++m) {
          result_bytes += (batch[m].template get<8>() * sizeof(T) + 15) / 16 * 16;
        }
        pool.begin_results(slot, result_bytes);
      }

      size_type sparsity_offset = 0;
      auto key = batch[0].template get<0>();
      for (std::size_t m = 0; m < nb; ++m) {
        auto& m_key       = batch[m].template get<0>();
        auto& m_node_in   = batch[m].template get<1>();
        auto& m_p_in      = batch[m].template get<2>();
        auto& m_result_in = batch[m].template get<3>();
        // No per-member tmp extraction anymore -- see CompressBatchArg's
        // comment: every member's transform workspace now comes from one
        // shared, occupancy-sized pool instead (ensure_scratch in
        // submit_compress_kernel_batched). d_sumsq stays per-member.
        auto& m_d_sumsq   = batch[m].template get<4>();
        auto& m_in_views  = batch[m].template get<5>();
        auto& m_p_tensor      = batch[m].template get<6>(); // real p tensor: sparsity source AND this member's p_in scatter destination
        auto& m_result_tensor = batch[m].template get<7>(); // real result (d) tensor: likewise for result_in
        const size_type m_n_nonzero = batch[m].template get<8>();
        const auto* m_kept_children = batch[m].template get<9>(); // this member's children's KeptInfo pointers, nullptr if it cannot truncate
        const T m_trunc_tol = batch[m].template get<10>(); // this member's own truncate_tol(key, ...); 0 disables
        auto& m_ns_in = batch[m].template get<11>(); // this node's own non-standard coeffs, empty unless compressing from non-standard form
        const size_type n = static_cast<size_type>(m_result_in.dim(0)); // structural N

        sparsity_to_bytes(m_p_tensor.sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset]), n);
        sparsity_to_bytes(m_result_tensor.sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset + n]), n);
        slot.extra_dsts.push_back(const_cast<T*>(m_p_tensor.buffer().device_ptr_on(device)));
        slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
        slot.extra_sizes.push_back(n);
        slot.extra_dsts.push_back(const_cast<T*>(m_result_tensor.buffer().device_ptr_on(device)));
        slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset + n]);
        slot.extra_sizes.push_back(n);

        sparsity_offset += 2 * n;

        // Pack the children's kept bits right behind; an empty KeptInfo (a
        // true leaf) leaves its row zero, i.e. "not kept".
        size_type kept_offset = no_child_kept;
        if (m_kept_children != nullptr) {
          kept_offset = sparsity_offset;
          unsigned char* packed = &slot.sparsity[sparsity_offset];
          for (size_type c = 0; c < num_children; ++c) {
            const auto& ck = *(*m_kept_children)[c];
            for (size_type i = 0; i < n; ++i) {
              packed[c*n + i] = (!ck.empty() && ck[i] != T(0)) ? 1 : 0;
            }
          }
          sparsity_offset += num_children * n;
        }

        T* m_sumsq_ptr;
        if (slot_results) {
          T* host_dst = m_d_sumsq.empty() ? nullptr : m_d_sumsq.host_ptr();
          m_sumsq_ptr = pool.template add_result<T>(slot, host_dst, m_n_nonzero, false);
        } else {
          m_sumsq_ptr = m_d_sumsq.current_device_ptr();
        }
        slot.args.emplace_back(m_key, m_node_in, m_p_in, m_result_in,
                               m_sumsq_ptr, m_in_views, n, kept_offset, m_trunc_tol, m_ns_in, no_child_kept);

        slot.offsets[m + 1] = slot.offsets[m] + m_n_nonzero;
      }
      const size_type total_nonzero = slot.offsets[nb];
      submit_compress_kernel_batched<T, NDIM>(pool, slot, total_nonzero, K, is_ns, hgT, ttg::device::current_stream());
    }

    /** bytes in host memory, copied to the start of a device buffer with a batch */
    struct CompressSparsityPush {
      void* dst;
      const void* src;
      size_type size;
    };

    /** one node compressed by a task of make_compress_combined with two levels */
    template <typename T, Dimension NDIM>
    struct Compress2Launch {
      using view_type = SparseTensorView<T, NDIM+1>;
      Key<NDIM> key;
      view_type node_in, p, result;
      std::array<view_type, Key<NDIM>::num_children()> in_views;
      size_type n = 0, n_nonzero = 0;
      T* d_sumsq_dev = nullptr;  // without results_via_slot()
      T* d_sumsq_host = nullptr; // with results_via_slot(): where the host reads them, or nullptr
      T trunc_tol = 0;
      std::vector<unsigned char> child_kept; // [num_children x n], empty if the node cannot truncate
      int kept_out_row = -1;     // step 1: the row of the task's step-2 child_kept it writes, -1 none
    };

    /**
     * What a task of make_compress_combined with two levels passes through coop(): step 1
     * (the children compressed by the task), step 2 (the task's key, which reads the
     * scaling coefficients step 1 wrote and their "kept" bits), and the sparsity bytes of
     * the outputs.
     */
    template <typename T, Dimension NDIM>
    struct Compress2BatchMember {
      std::vector<Compress2Launch<T, NDIM>> step1;
      Compress2Launch<T, NDIM> step2;
      std::vector<CompressSparsityPush> sparsity;
    };

    /**
     * The batched launches of make_compress_combined with two levels, called by every
     * member with the batch_view of its `co_await ttg::device::coop<Key<NDIM>>(key,
     * member)`; the leader submits the batch. One grouped copy carries the arguments and
     * the bytes of both steps; then compress_kernel_batched runs over step 1 of every
     * member, which also writes whether each function is kept into the child_kept bytes
     * of step 2, and over step 2.
     */
    template <typename T, Dimension NDIM, typename BatchView, typename HgtT>
    void submit_compress_2level_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<CompressBatchArg<T, NDIM>>& registry,
      size_type K,
      bool is_ns,
      const HgtT& hgT)
    {
      using arg_t = CompressBatchArg<T, NDIM>;
      using member_t = Compress2BatchMember<T, NDIM>;
      using launch_t = Compress2Launch<T, NDIM>;
      if (!batch.is_leader()) return;
      BatchRange batch_range("compress_2level", batch.size());

      const std::size_t nb = batch.size();
      auto member = [&](std::size_t m) -> const member_t& { return batch[m].template get<1>(); };
      const bool slot_results = results_via_slot();
      size_type n1 = 0, staged_bytes = 0;
      std::size_t result_bytes = 0;
      auto count_launch = [&](const launch_t& l) {
        staged_bytes += l.child_kept.size();
        result_bytes += (l.n_nonzero * sizeof(T) + 15) / 16 * 16;
      };
      for (std::size_t m = 0; m < nb; ++m) {
        n1 += member(m).step1.size();
        for (const auto& l : member(m).step1) count_launch(l);
        count_launch(member(m).step2);
        for (const auto& p : member(m).sparsity) staged_bytes += p.size;
      }
      const size_type num_args = n1 + nb;

      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      auto& slot = pool.acquire(num_args, num_args + 2, staged_bytes);
      slot.args.clear();
      slot.offsets.clear();
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.sparsity.resize(staged_bytes);
      if (slot_results) pool.begin_results(slot, result_bytes);

      size_type staged = 0;
      auto stage = [&](const void* src, size_type size) {
        std::memcpy(&slot.sparsity[staged], src, size);
        const size_type offset = staged;
        staged += size;
        return offset;
      };
      /* the sparsity of the outputs, and the child_kept bytes of step 2, which step 1 completes */
      std::vector<size_type> kept2(nb, no_child_kept);
      for (std::size_t m = 0; m < nb; ++m) {
        for (const auto& p : member(m).sparsity) {
          const size_type offset = stage(p.src, p.size);
          slot.extra_dsts.push_back(p.dst);
          slot.extra_srcs.push_back(&slot.sparsity[offset]);
          slot.extra_sizes.push_back(p.size);
        }
        const auto& ck = member(m).step2.child_kept;
        if (!ck.empty()) kept2[m] = stage(ck.data(), ck.size());
      }
      auto add_arg = [&](const launch_t& l, size_type kept_out) {
        const size_type kept = l.child_kept.empty() ? no_child_kept : stage(l.child_kept.data(), l.child_kept.size());
        T* sumsq = slot_results ? pool.template add_result<T>(slot, l.d_sumsq_host, l.n_nonzero, false) : l.d_sumsq_dev;
        slot.args.emplace_back(l.key, l.node_in, l.p, l.result, sumsq, l.in_views, l.n, kept, l.trunc_tol,
                               SparseTensorView<T, NDIM+1>{}, kept_out);
        slot.offsets.push_back(slot.offsets.back() + l.n_nonzero);
      };
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        for (const auto& l : member(m).step1) {
          const size_type kept_out = (l.kept_out_row < 0 || kept2[m] == no_child_kept)
                                   ? no_child_kept : kept2[m] + static_cast<size_type>(l.kept_out_row) * member(m).step2.n;
          add_arg(l, kept_out);
        }
      }
      const size_type total1 = slot.offsets.back();
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        const auto& l = member(m).step2;
        /* step 2 reads child_kept from the bytes staged above */
        slot.args.emplace_back(l.key, l.node_in, l.p, l.result,
                               slot_results ? pool.template add_result<T>(slot, l.d_sumsq_host, l.n_nonzero, false)
                                            : l.d_sumsq_dev,
                               l.in_views, l.n, kept2[m], l.trunc_tol, SparseTensorView<T, NDIM+1>{}, no_child_kept);
        slot.offsets.push_back(slot.offsets.back() + l.n_nonzero);
      }
      const size_type total2 = slot.offsets.back();

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, num_args, slot.offsets.size(), pool.device_id, stream);
      if (total1 > 0) {
        launch_compress_kernel_batched<T, NDIM>(pool, slot, slot.dev_args, slot.dev_offsets, n1, total1, K, is_ns,
                                                hgT, stream);
      }
      launch_compress_kernel_batched<T, NDIM>(pool, slot, slot.dev_args + n1, slot.dev_offsets + n1 + 1,
                                              static_cast<size_type>(nb), total2, K, is_ns, hgT, stream);
      pool.mark_submitted(slot, stream);
    }

    /**
     * The parts of a compress member's record (see mra/misc/packed_member.h) that do not
     * depend on where its inputs live: the sparsity bytes of p and the result, copied to the
     * start of their device buffers, and, where kept_children is not null, the children's
     * kept bits as [num_children x n] bytes, whose record offset is returned (no_child_kept
     * otherwise; the argument's child_kept_offset then needs PackedMemberBuilder::record_offset).
     */
    template <typename T, Dimension NDIM, typename PTensor, typename DTensor, typename KeptChildren>
    size_type pack_compress_outputs(PackedMemberBuilder<CompressBatchArg<T, NDIM>>& b,
                                    const PTensor& p, const DTensor& d, size_type n,
                                    const KeptChildren* kept_children)
    {
      constexpr size_type num_children = Key<NDIM>::num_children();
      {
        auto [off, bytes] = b.payload(2 * n);
        sparsity_to_bytes(p.sparsity(), reinterpret_cast<SparsityState*>(bytes), n);
        sparsity_to_bytes(d.sparsity(), reinterpret_cast<SparsityState*>(bytes + n), n);
        /* an output without nonzero functions may have no buffer */
        if (p.buffer().size() > 0) b.copy(off, n, b.buffer(p.buffer()), 0);
        if (d.buffer().size() > 0) b.copy(off + n, n, b.buffer(d.buffer()), 0);
      }
      if (kept_children == nullptr) return no_child_kept;
      auto [off, packed] = b.payload(num_children * n);
      for (size_type c = 0; c < num_children; ++c) {
        const auto& ck = *(*kept_children)[c];
        for (size_type i = 0; i < n; ++i) packed[c*n + i] = (!ck.empty() && ck[i] != T(0)) ? 1 : 0;
      }
      return off;
    }

    /**
     * submit_compress_batch_leader for members that packed their own records (one argument
     * each, launch group 0), called with the batch_view of `co_await
     * ttg::device::coop<Key<NDIM>>(key, ref)`. The members' sums of squares go wherever
     * their arguments point (pinned memory of the member).
     */
    template <typename T, Dimension NDIM, typename BatchView, typename HgtT>
    PackedRecords submit_compress_packed_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<CompressBatchArg<T, NDIM>>& registry,
      size_type K,
      bool is_ns,
      const HgtT& hgT)
    {
      using arg_t = CompressBatchArg<T, NDIM>;
      if (!batch.is_leader()) return {};
      BatchRange batch_range("compress", batch.size());
      auto& pool = registry.get(ttg::device::current_device());
      return submit_packed_batch<arg_t, 1>(batch, pool, [&](const PackedBatch& b, auto& slot, ttg::device::Stream stream) {
        launch_compress_kernel_batched<T, NDIM>(pool, slot, reinterpret_cast<arg_t*>(b.args[0]), b.offsets[0],
                                                b.num_args[0], b.total_items[0], K, is_ns, hgT, stream, b.dev);
      });
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
/* explicit instantiation */
extern template
void submit_compress_kernel<double, 3>(
    const Key<3>& key,
    size_type N,
    size_type n_nonzero,
    size_type K,
    bool is_ns,
    const SparseTensorView<const double, 3+1>& in_view,
    SparseTensorView<double, 3+1>& p_view,
    SparseTensorView<double, 3+1>& result_view,
    const SparseTensorView<double, 2>& hgT_view,
    double* tmp,
    double* d_sumsq,
    const std::array<SparseTensorView<double, 3+1>, Key<3>::num_children()>& in_views,
    const SparseTensorView<const double, 3+1>& ns_view,
    const unsigned char* child_kept,
    double trunc_tol,
    ttg::device::Stream stream);
#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra

#endif // MRA_KERNELS_COMPRESS_H
