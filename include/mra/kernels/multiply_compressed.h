#ifndef MRA_KERNELS_MULTIPLY_COMPRESSED_H
#define MRA_KERNELS_MULTIPLY_COMPRESSED_H

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>

#include "mra/misc/key.h"
#include "mra/misc/domain.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/sparsity.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/child_slice.h"
#include "mra/kernels/transform.h"
#include "mra/kernels/fcube_for_mul.h"
#include "mra/misc/device_batch_pool.h"
#include "mra/misc/packed_member.h"

/**
 * Kernels for the product of functions given in compressed form, fused with the
 * descent that reconstruct would do (Algorithm B of "Compressed-form
 * multiplication in MADNESS"): at a node, [s, d] of each factor is unfiltered
 * into the scaling coefficients of the children, which are either multiplied
 * right away (where the product ends at the child) or passed down. The product
 * itself is the leaf product of madness::FunctionImpl::do_mul: values at the
 * quadrature points of the leaf, product, back to coefficients.
 */

namespace mra {

  namespace detail {

    /** what a work item does for one child of the node */
    enum MulCompressedChild : std::uint8_t {
      MULC_NONE = 0,  // nothing
      MULC_LEAF = 1,  // the product ends at the child: multiply into the child's product node
      MULC_PASS = 2,  // the child has a task: pass the scaling coefficients of both factors down
    };

    /**
     * One output function at one node. type 0: the product ends at the node itself,
     * multiply the scaling coefficients passed down by the parent. type 1: unfilter both
     * factors and handle the children as `child` says.
     */
    template <Dimension NDIM>
    struct MulCompressedWork {
      size_type j;        // output function
      size_type ia;       // function of the first factor (j, 0 when it is broadcast, or mapped)
      size_type ib;       // function of the second factor (j, or mapped); its s_in entry is NA+j
      std::uint8_t type;
      std::uint8_t a_inner; // the first factor has wavelet coefficients for ia at the node
      std::uint8_t b_inner; // likewise the second factor for ib
      std::uint8_t write_a; // this item passes the first factor down (one item per function ia)
      std::array<std::uint8_t, Key<NDIM>::num_children()> child;
    };

  } // namespace detail

  namespace detail {

    /**
     * The arguments of one launch of multiply_compressed_kernel that differ between the
     * launches of a task of the two-level multiply (make_multiply_compressed_2level): work
     * is the index of the launch's first work item in the task's list.
     */
    template <typename T, Dimension NDIM>
    struct MulCompressedLaunch {
      Key<NDIM> key;
      SparseTensorView<T, NDIM+1> a_node, b_node, s_in, result;
      std::array<SparseTensorView<T, NDIM+1>, Key<NDIM>::num_children()> out_arr;
      size_type work;
      size_type n_items;
      T* tmp;
    };

  } // namespace detail

  template<Dimension NDIM>
  SCOPE size_type multiply_compressed_tmp_size(size_type K) {
    const size_type K2NDIM = std::pow(K, NDIM);
    const size_type TWOK2NDIM = std::pow(2*K, NDIM);
    return 4*TWOK2NDIM + 4*K2NDIM; // t, ua, ub, workspace; sa, sb, value cubes a and b
  }

  namespace detail {

    /**
     * Scaling coefficients of the children of `key` from [s, d] of one function:
     * d from the compressed node (null if there is none), s passed down by the
     * parent, or the s-block of the compressed node at the root (as reconstruct).
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void multiply_compressed_unfilter(
      const Key<NDIM>& key,
      size_type K,
      const DenseTensorView<const T, NDIM>& d,
      const DenseTensorView<const T, NDIM>& s,
      DenseTensorView<T, NDIM>& t,
      DenseTensorView<T, NDIM>& u,
      const concepts::TensorView<2> auto& hg,
      T* workspace)
    {
      t = d; // zero if there is no node
      SYNCTHREADS();
      if (key.level() > 0) {
        t(get_child_slice<NDIM>(key, K, 0)) = s;
        SYNCTHREADS();
      }
      transform(t, hg, u, workspace);
      SYNCTHREADS();
    }

    /**
     * out = a*b at `key` (b == a for a square), from scaling coefficients at `key`.
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void multiply_compressed_product(
      const Domain<NDIM>& D,
      const Key<NDIM>& key,
      const DenseTensorView<const T, NDIM>& a,
      const DenseTensorView<const T, NDIM>& b,
      bool square,
      DenseTensorView<T, NDIM>& acube,
      DenseTensorView<T, NDIM>& bcube,
      DenseTensorView<T, NDIM>& out,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      size_type K,
      T* workspace)
    {
      if (a.data() == nullptr) acube = T(0);
      else fcube_for_mul<T, NDIM>(D, key, key, a, acube, phibar, phi, quad_x, K, workspace);
      SYNCTHREADS();
      if (square) {
        foreach_idx(acube, [&](size_type i) { acube[i] *= acube[i]; });
      } else {
        if (b.data() == nullptr) bcube = T(0);
        else fcube_for_mul<T, NDIM>(D, key, key, b, bcube, phibar, phi, quad_x, K, workspace);
        SYNCTHREADS();
        foreach_idx(acube, [&](size_type i) { acube[i] *= bcube[i]; });
      }
      SYNCTHREADS();
      transform(acube, phibar, out, workspace);
      const T scale = std::pow(T(0.5), T(0.5*NDIM*key.level())) * std::sqrt(D.template get_volume<T>());
      out *= scale;
      SYNCTHREADS();
    }

#ifdef MRA_HAVE_TRANSFORM_DMMA
    /**
     * The products at the children of `key` that end there (MULC_LEAF), one
     * child per warp, on tensor cores (see accel::mma::transform_warp): from the
     * child's slice of ua (and ub), values = s1*T(a) (times s1*T(b), or squared)
     * with phi (as fcube_for_mul, whose parameter named phibar receives phi),
     * then dst = s2*T(values) with phibar. Each warp keeps its values in its
     * own K^3 part of t, which is free once the factors are unfiltered. Requires
     * accel::mma::transform_warp_available<T, NDIM>(K); called by all threads.
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void multiply_compressed_leaf_children_warp(
      const Domain<NDIM>& D,
      const Key<NDIM>& key,
      const MulCompressedWork<NDIM>& w,
      const T* ua,
      const T* ub,
      T* t,
      auto* child_v,       // the product of each child (see multiply_compressed_process_one)
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<2> auto& phibar,
      bool square,
      size_type K)
    {
      using namespace accel::mma;
      static_assert(NDIM == 3, "warp-parallel children: NDIM=3 only");
      const int nwarps = block_size() / MRA_WARP_SIZE;
      const int warp = thread_id() / MRA_WARP_SIZE;
      const size_type K2 = 2*K;
      if (warp < nwarps) {
        T* W = transform_warp_buffer<T>(K);
        T* values = t + warp * K*K*K; // nwarps <= 8 = (2K)^3/K^3
        const T* pf = phi.data();    // coefficients to values
        const T* pb = phibar.data(); // values to coefficients
        for (int c = warp; c < (int)Key<NDIM>::num_children(); c += nwarps) {
          if (w.child[c] != MULC_LEAF) continue;
          const Level level = key.level() + 1;
          /* coefficients to values (fcube_for_mul at the child itself) and back */
          const T s1 = std::pow(T(2), T(0.5*NDIM*level)) / std::sqrt(D.template get_volume<T>());
          const T s2 = std::pow(T(0.5), T(0.5*NDIM*level)) * std::sqrt(D.template get_volume<T>());
          /* the child's slice of the (2K)^3 unfiltered cubes, see get_child_slice */
          const size_type off = (c & 1)*K*K2*K2 + ((c >> 1) & 1)*K*K2 + ((c >> 2) & 1)*K;
          if (square) {
            transform_warp<T, NDIM, TransformEpilogue::Square>(K, ua + off, K2, K2*K2, pf, values, s1, W);
          } else {
            transform_warp<T, NDIM, TransformEpilogue::Scale>(K, ua + off, K2, K2*K2, pf, values, s1, W);
            transform_warp<T, NDIM, TransformEpilogue::Mul>(K, ub + off, K2, K2*K2, pf, values, s1, W);
          }
          T* dst = child_v[c].data();
          transform_warp<T, NDIM, TransformEpilogue::Scale>(K, values, K, K*K, pb, dst, s2, W);
        }
      }
      SYNCTHREADS();
    }
#endif // MRA_HAVE_TRANSFORM_DMMA

    /**
     * Work item `pos` at node `key`, executed by one block.
     *
     * s_in holds the scaling coefficients passed down by the parent: functions
     * [0, NA) of the first factor, then (unless square) [NA, NA+N) of the second, per product
     * (a work item reads factor a_ia and b_ib, see MulCompressedWork).
     * out_arr[c] is, for each child c, either the product node of c (a child without
     * a task, indexed by j) or the scaling coefficients passed to the task of c (laid
     * out as s_in). result is the product node of `key`.
     */
    template <typename T, Dimension NDIM>
    DEVSCOPE void multiply_compressed_process_one(
      const Domain<NDIM>& D,
      const Key<NDIM>& key,
      const concepts::TensorView<NDIM+1> auto& a_node,
      const concepts::TensorView<NDIM+1> auto& b_node,
      const concepts::TensorView<NDIM+1> auto& s_in,
      concepts::TensorView<NDIM+1> auto& result,
      concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto& out_arr,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      const MulCompressedWork<NDIM>* work,
      size_type NA,
      bool square,
      size_type K,
      T* tmp,
      size_type pos)
    {
      SHARED MulCompressedWork<NDIM> w;
      SHARED DenseTensorView<const T, NDIM> da, db, sa_in, sb_in, ca, cb;
      SHARED DenseTensorView<T, NDIM> t, ua, ub, sa, sb, acube, bcube, dst;
      SHARED T* workspace;
      using out_sub_t = std::remove_cvref_t<decltype(out_arr[0](size_type(0)))>;
      using res_sub_t = std::remove_cvref_t<decltype(result(size_type(0)))>;
      /* the item's entries of the output views, found once per item by the first warp
       * (indexing a sparse view counts the allocated entries before the function, see
       * offset_of): of each child the product (MULC_LEAF) or the first factor passed down
       * (MULC_PASS), and the second factor passed down */
      SHARED out_sub_t child_v[Key<NDIM>::num_children()];
      SHARED out_sub_t child_b[Key<NDIM>::num_children()];
      SHARED res_sub_t res_v;
      const size_type K2NDIM = std::pow(K, NDIM);
      const size_type TWOK2NDIM = std::pow(2*K, NDIM);
      if (is_team_lead()) {
        w = work[pos];
        T* block_tmp = &tmp[pos*multiply_compressed_tmp_size<NDIM>(K)];
        t  = DenseTensorView<T, NDIM>(&block_tmp[0*TWOK2NDIM], 2*K, 2*K, 2*K);
        ua = DenseTensorView<T, NDIM>(&block_tmp[1*TWOK2NDIM], 2*K, 2*K, 2*K);
        ub = DenseTensorView<T, NDIM>(&block_tmp[2*TWOK2NDIM], 2*K, 2*K, 2*K);
        workspace = &block_tmp[3*TWOK2NDIM];
        sa    = DenseTensorView<T, NDIM>(&block_tmp[4*TWOK2NDIM + 0*K2NDIM], K, K, K);
        sb    = DenseTensorView<T, NDIM>(&block_tmp[4*TWOK2NDIM + 1*K2NDIM], K, K, K);
        acube = DenseTensorView<T, NDIM>(&block_tmp[4*TWOK2NDIM + 2*K2NDIM], K, K, K);
        bcube = DenseTensorView<T, NDIM>(&block_tmp[4*TWOK2NDIM + 3*K2NDIM], K, K, K);
      }
#ifdef HAVE_DEVICE_ARCH
      if (thread_id() < MRA_WARP_SIZE)
#endif
      {
        const MulCompressedWork<NDIM> wl = work[pos]; // the same in every lane: uniform branches
        const bool lead = is_team_lead();
        /* wavelet coefficients only where the factor's tree continues below the node */
        if (wl.a_inner) { auto v = view_at_warp(a_node, wl.ia); if (lead) da = std::move(v); }
        else if (lead)  da = DenseTensorView<const T, NDIM>(nullptr, 2*K, 2*K, 2*K);
        { auto v = view_at_warp(s_in, wl.ia); if (lead) sa_in = std::move(v); }
        if (!square) {
          if (wl.b_inner) { auto v = view_at_warp(b_node, wl.ib); if (lead) db = std::move(v); }
          else if (lead)  db = DenseTensorView<const T, NDIM>(nullptr, 2*K, 2*K, 2*K);
          { auto v = view_at_warp(s_in, NA + wl.j); if (lead) sb_in = std::move(v); }
        }
        if (wl.type == 0) {
          auto v = view_at_warp(result, wl.j);
          if (lead) res_v = std::move(v);
        } else {
          for (size_type c = 0; c < Key<NDIM>::num_children(); ++c) {
            if (wl.child[c] == MULC_LEAF) {
              auto v = view_at_warp(out_arr[c], wl.j);
              if (lead) child_v[c] = std::move(v);
            } else if (wl.child[c] == MULC_PASS) {
              if (wl.write_a) { auto v = view_at_warp(out_arr[c], wl.ia); if (lead) child_v[c] = std::move(v); }
              if (!square) { auto v = view_at_warp(out_arr[c], NA + wl.j); if (lead) child_b[c] = std::move(v); }
            }
          }
        }
      }
      SYNCTHREADS();
      if (w.type == 0) {
        /* the product ends here */
        if (is_team_lead()) dst = res_sub_t(res_v);
        SYNCTHREADS();
        multiply_compressed_product<T, NDIM>(D, key, sa_in, sb_in, square, acube, bcube, dst,
                                             phibar, phi, quad_x, K, workspace);
      } else {
        multiply_compressed_unfilter<T, NDIM>(key, K, da, sa_in, t, ua, hg, workspace);
        if (!square) multiply_compressed_unfilter<T, NDIM>(key, K, db, sb_in, t, ub, hg, workspace);
        bool leaves_done = false;
#ifdef MRA_HAVE_TRANSFORM_DMMA
        if constexpr (NDIM == 3 && std::is_same_v<T, double>) {
          if (accel::mma::transform_warp_available<T, NDIM>(K)) {
            multiply_compressed_leaf_children_warp<T, NDIM>(D, key, w, ua.data(), ub.data(), t.data(), child_v,
                                                            phi, phibar, square, K);
            leaves_done = true;
          }
        }
#endif // MRA_HAVE_TRANSFORM_DMMA
        for (size_type c = 0; c < Key<NDIM>::num_children(); ++c) {
          const auto child_slice = get_child_slice<NDIM>(key, K, c);
          if (w.child[c] == MULC_LEAF && !leaves_done) {
            if (is_team_lead()) {
              dst = out_sub_t(child_v[c]);
              ca = DenseTensorView<const T, NDIM>(sa.data(), K, K, K);
              cb = DenseTensorView<const T, NDIM>(sb.data(), K, K, K);
            }
            SYNCTHREADS();
            sa = ua(child_slice);
            if (!square) sb = ub(child_slice);
            SYNCTHREADS();
            multiply_compressed_product<T, NDIM>(D, key.child_at(c), ca, cb, square, acube, bcube, dst,
                                                 phibar, phi, quad_x, K, workspace);
          } else if (w.child[c] == MULC_PASS) {
            if (w.write_a) {
              if (is_team_lead()) dst = out_sub_t(child_v[c]);
              SYNCTHREADS();
              dst = ua(child_slice);
              SYNCTHREADS();
            }
            if (!square) {
              if (is_team_lead()) dst = out_sub_t(child_b[c]);
              SYNCTHREADS();
              dst = ub(child_slice);
              SYNCTHREADS();
            }
          }
        }
      }
      SYNCTHREADS(); // shared state is rewritten by the next call
    }

    template <typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void multiply_compressed_kernel(
      const Domain<NDIM>& D,
      const Key<NDIM> key,
      const concepts::TensorView<NDIM+1> auto a_node,
      const concepts::TensorView<NDIM+1> auto b_node,
      const concepts::TensorView<NDIM+1> auto s_in,
      concepts::TensorView<NDIM+1> auto result,
      concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto out_arr,
      const concepts::TensorView<2> auto hg,
      const concepts::TensorView<2> auto phibar,
      const concepts::TensorView<2> auto phi,
      const concepts::TensorView<1> auto quad_x,
      const MulCompressedWork<NDIM>* work,
      size_type NA,
      bool square,
      size_type n_items,
      size_type K,
      T* tmp)
    {
      for (size_type pos = blockIdx.x; pos < n_items; pos += gridDim.x) {
        multiply_compressed_process_one<T, NDIM>(D, key, a_node, b_node, s_in, result, out_arr,
                                                 hg, phibar, phi, quad_x, work, NA, square, K, tmp, pos);
      }
    }
  } // namespace detail

  namespace detail {
    /**
     * Dynamic shared memory of the multiply-compressed kernels: W of the
     * block-wide tensor-core transform of the unfiltering (2K), or W of every
     * warp for the warp-parallel children (K), whichever is more; above 48KB
     * at K=10, see detail::configure_kernel_smem.
     */
    template <typename T, Dimension NDIM>
    size_type multiply_compressed_smem_size(size_type K, const Dim3& thread_dims) {
      const size_type nwarps = (thread_dims.x * thread_dims.y * thread_dims.z) / 32;
      return std::max<size_type>(transform_shmem_size<T, NDIM>(2*K, std::numeric_limits<size_type>::max()),
                                 accel::mma::transform_warp_shmem_size<T, NDIM>(K, nwarps));
    }
  } // namespace detail

  template <typename T, Dimension NDIM>
  void submit_multiply_compressed_kernel(
    const Domain<NDIM>& D,
    const Key<NDIM>& key,
    const concepts::TensorView<NDIM+1> auto& a_node,
    const concepts::TensorView<NDIM+1> auto& b_node,
    const concepts::TensorView<NDIM+1> auto& s_in,
    concepts::TensorView<NDIM+1> auto& result,
    const concepts::TensorViewArray<NDIM+1, Key<NDIM>::num_children()> auto& out_arr,
    const concepts::TensorView<2> auto& hg,
    const concepts::TensorView<2> auto& phibar,
    const concepts::TensorView<2> auto& phi,
    const concepts::TensorView<1> auto& quad_x,
    const detail::MulCompressedWork<NDIM>* work,
    size_type NA,
    bool square,
    size_type n_items,
    size_type K,
    T* tmp,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    Dim3 thread_dims = max_thread_dims(2*K);
    /* W of the tensor-core transform in shared memory even above 48KB (K=10) */
    const size_type smem_size = detail::multiply_compressed_smem_size<T, NDIM>(K, thread_dims);
    detail::configure_kernel_smem(
      detail::multiply_compressed_kernel<T, NDIM, std::decay_t<decltype(a_node)>, std::decay_t<decltype(b_node)>,
                                         std::decay_t<decltype(s_in)>, std::decay_t<decltype(result)>,
                                         std::decay_t<decltype(out_arr)>, std::decay_t<decltype(hg)>,
                                         std::decay_t<decltype(phibar)>, std::decay_t<decltype(phi)>,
                                         std::decay_t<decltype(quad_x)>>, smem_size);
    CALL_KERNEL(detail::multiply_compressed_kernel, n_items, thread_dims, smem_size, stream,
      (D, key, a_node, b_node, s_in, result, out_arr, hg, phibar, phi, quad_x, work, NA, square, n_items, K, tmp));
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for make_multiply_compressed/make_square_compressed, used by
   * ttg::device::coop()/TT::set_batch_matcher(). The operator data (D, hg, phibar,
   * phi, quad_x, K) and whether the TT squares are the same for every node of the
   * TT, so batching is unrestricted; the views, work items and scratch of each node
   * travel per member. The combined launch is flattened over the sum of each member's
   * work items.
   */
  namespace detail {

    template <typename T, Dimension NDIM>
    using MulCompressedBatchArg = std::tuple<
      Key<NDIM>,                                                          // key
      SparseTensorView<T, NDIM+1>,                                        // a_node
      SparseTensorView<T, NDIM+1>,                                        // b_node
      SparseTensorView<T, NDIM+1>,                                        // s_in
      SparseTensorView<T, NDIM+1>,                                        // result
      std::array<SparseTensorView<T, NDIM+1>, Key<NDIM>::num_children()>, // out_arr
      size_type,                                                          // work items: byte offset into the
                                                                          // slot's staged bytes (slot.dev_src)
      size_type,                                                          // NA
      T*                                                                  // tmp: indexed by local position
    >;

    struct MulCompressedBatchArgIdx {
      static constexpr std::size_t key = 0, a_node = 1, b_node = 2, s_in = 3, result = 4, out_arr = 5,
                                   work = 6, NA = 7, tmp = 8;
    };

    template <typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void multiply_compressed_kernel_batched(
      MulCompressedBatchArg<T, NDIM>* args, // device ptr, size == num_members
      const size_type* member_offsets,      // device ptr, size == num_members+1
      size_type num_members,
      size_type total_items,
      const Domain<NDIM>& D,
      const concepts::TensorView<2> auto hg,
      const concepts::TensorView<2> auto phibar,
      const concepts::TensorView<2> auto phi,
      const concepts::TensorView<1> auto quad_x,
      bool square,
      size_type K,
      const unsigned char* staged)          // device copy of the slot's staged bytes (slot.dev_src)
    {
      using idx = MulCompressedBatchArgIdx;
      SHARED size_type member;
      SHARED size_type local_pos;
      for (size_type pos = blockIdx.x; pos < total_items; pos += gridDim.x) {
        if (is_team_lead()) {
          member = find_member_for_pos(member_offsets, num_members, pos, &local_pos);
        }
        SYNCTHREADS();
        auto& arg = args[member];
        multiply_compressed_process_one<T, NDIM>(D, std::get<idx::key>(arg), std::get<idx::a_node>(arg),
                                                 std::get<idx::b_node>(arg), std::get<idx::s_in>(arg),
                                                 std::get<idx::result>(arg), std::get<idx::out_arr>(arg),
                                                 hg, phibar, phi, quad_x,
                                                 reinterpret_cast<const MulCompressedWork<NDIM>*>(staged + std::get<idx::work>(arg)),
                                                 std::get<idx::NA>(arg), square, K, std::get<idx::tmp>(arg),
                                                 local_pos);
      }
    }

    /**
     * Launches multiply_compressed_kernel_batched on the marshalled batch (see
     * submit_multiply_compressed_batch_leader); staged is the slot's staged bytes on
     * the device, holding the work items.
     */
    template <typename T, Dimension NDIM>
    void launch_multiply_compressed_kernel_batched(
      MulCompressedBatchArg<T, NDIM>* args,
      const size_type* member_offsets,
      size_type num_members,
      size_type total_items,
      const Domain<NDIM>& D,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      bool square,
      size_type K,
      const unsigned char* staged,
      ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
    {
      Dim3 thread_dims = max_thread_dims(2*K);
      const size_type smem_size = multiply_compressed_smem_size<T, NDIM>(K, thread_dims);
      configure_kernel_smem(multiply_compressed_kernel_batched<T, NDIM, std::decay_t<decltype(hg)>,
                                                              std::decay_t<decltype(phibar)>, std::decay_t<decltype(phi)>,
                                                              std::decay_t<decltype(quad_x)>>, smem_size);
      CALL_KERNEL((multiply_compressed_kernel_batched<T, NDIM>), total_items, thread_dims, smem_size, stream,
                  (args, member_offsets, num_members, total_items, D,
                   hg, phibar, phi, quad_x, square, K, staged));
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

    /**
     * Called by every member of a batch with the batch_view returned by its
     * `co_await ttg::device::coop<Key<NDIM>>(key, a_view, b_view, s_view, result_view,
     * out_views, work, NA, tmp, result, out, n_items)` (result and out the nodes, for
     * their sparsity; work the member's n_items work items in host memory); the leader
     * marshals every member and submits one combined launch. The sparsity of the result
     * and of every allocated child node of each member is copied to its device buffer
     * as part of the single H2D copy of the batch, and the work items are staged with
     * it, read by the kernel in place. max_functions bounds the number of functions of
     * any of those nodes.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_multiply_compressed_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<MulCompressedBatchArg<T, NDIM>>& registry,
      const Domain<NDIM>& D,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      bool square,
      size_type K,
      size_type max_functions)
    {
      using arg_t = MulCompressedBatchArg<T, NDIM>;
      constexpr size_type num_children = Key<NDIM>::num_children();
      if (!batch.is_leader()) return;
      BatchRange batch_range("multiply_compressed", batch.size());

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      const std::size_t max_batch = registry.get_max_batch_size();
      auto& slot = pool.acquire(max_batch, max_batch + 1, max_batch * (num_children + 1) * max_functions);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();

      /* the nodes whose sparsity is pushed: the result, and the children that were allocated */
      auto for_each_output = [&](std::size_t m, auto&& fn) {
        fn(batch[m].template get<9>());
        for (auto& o : batch[m].template get<10>()) if (!o.empty()) fn(o);
      };
      size_type total_sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        for_each_output(m, [&](auto& node) { total_sparsity_bytes += node.coeffs().dim(0); });
      }
      /* the work items of every member follow the sparsity bytes, each aligned (the
       * staged bytes start 16-byte aligned on the device, see submit_grouped_copy) */
      using work_t = MulCompressedWork<NDIM>;
      static_assert(std::is_trivially_copyable_v<work_t> && alignof(work_t) <= 16);
      auto align_work = [](size_type n) { return (n + 15) & ~size_type(15); };
      size_type total_staged_bytes = align_work(total_sparsity_bytes);
      for (std::size_t m = 0; m < nb; ++m) {
        total_staged_bytes += align_work(batch[m].template get<11>() * sizeof(work_t));
      }
      slot.sparsity.resize(total_staged_bytes);
      size_type work_offset = align_work(total_sparsity_bytes);

      size_type sparsity_offset = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        for_each_output(m, [&](auto& node) {
          const size_type n = node.coeffs().dim(0);
          sparsity_to_bytes(node.coeffs().sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset]), n);
          slot.extra_dsts.push_back(const_cast<T*>(node.coeffs().buffer().device_ptr_on(device)));
          slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
          slot.extra_sizes.push_back(n);
          sparsity_offset += n;
        });
        const size_type work_bytes = batch[m].template get<11>() * sizeof(work_t);
        std::memcpy(&slot.sparsity[work_offset], batch[m].template get<6>(), work_bytes);
        slot.args.emplace_back(batch[m].template get<0>(), batch[m].template get<1>(), batch[m].template get<2>(),
                               batch[m].template get<3>(), batch[m].template get<4>(), batch[m].template get<5>(),
                               work_offset, batch[m].template get<7>(), batch[m].template get<8>());
        work_offset += align_work(work_bytes);
        slot.offsets[m + 1] = slot.offsets[m] + batch[m].template get<11>();
      }
      const size_type total_items = slot.offsets[nb];

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, nb, slot.offsets.size(), pool.device_id, stream);
      launch_multiply_compressed_kernel_batched<T, NDIM>(slot.dev_args, slot.dev_offsets, static_cast<size_type>(nb),
                                                         total_items, D, hg, phibar, phi, quad_x, square, K,
                                                         slot.dev_src, stream);
      pool.mark_submitted(slot, stream);
    }

    /** sparsity bytes in host memory, copied to a device buffer along with a batch */
    struct SparsityPush {
      void* dst;
      const void* src;
      size_type size;
    };

    /**
     * What a task of the two-level multiply passes to coop(): its launches, step 1 first
     * (one), then step 2 (one per child with work items); its work items in host memory,
     * indexed by MulCompressedLaunch::work; the sparsity bytes of its outputs.
     */
    template <typename T, Dimension NDIM>
    struct MulCompressed2BatchMember {
      std::vector<MulCompressedLaunch<T, NDIM>> launches;
      const MulCompressedWork<NDIM>* work;
      size_type NA;
      std::vector<SparsityPush> sparsity;
    };

    /**
     * The batched launches of the two-level multiply, called by every member of a batch
     * with the batch_view returned by its `co_await ttg::device::coop<Key<NDIM>>(key,
     * member)` (a MulCompressed2BatchMember); the leader submits the batch. One grouped
     * copy carries the arguments of both steps, the work items and the sparsity bytes;
     * then multiply_compressed_kernel_batched runs twice, over the first launch of every
     * member (step 1) and over the others (step 2), which read what step 1 wrote.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_multiply_compressed_2level_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<MulCompressedBatchArg<T, NDIM>>& registry,
      const Domain<NDIM>& D,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      size_type K)
    {
      using arg_t = MulCompressedBatchArg<T, NDIM>;
      using work_t = MulCompressedWork<NDIM>;
      using member_t = MulCompressed2BatchMember<T, NDIM>;
      using launch_t = MulCompressedLaunch<T, NDIM>;
      static_assert(std::is_trivially_copyable_v<work_t> && alignof(work_t) <= 16);
      if (!batch.is_leader()) return;
      BatchRange batch_range("multiply_compressed_2level", batch.size());

      const std::size_t nb = batch.size();
      auto member = [&](std::size_t m) -> const member_t& { return batch[m].template get<1>(); };
      /* staged: the sparsity bytes, then the work items of every launch, each aligned (the
       * staged bytes start 16-byte aligned on the device, see submit_grouped_copy) */
      auto align_work = [](size_type n) { return (n + 15) & ~size_type(15); };
      size_type n2 = 0, sparsity_bytes = 0, work_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        n2 += member(m).launches.size() - 1;
        for (const auto& p : member(m).sparsity) sparsity_bytes += p.size;
        for (const auto& l : member(m).launches) work_bytes += align_work(l.n_items * sizeof(work_t));
      }
      const size_type num_args = nb + n2;
      const size_type staged_bytes = align_work(sparsity_bytes) + work_bytes;

      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      auto& slot = pool.acquire(num_args, num_args + 2, staged_bytes);
      slot.args.clear();
      slot.offsets.clear();
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.sparsity.resize(staged_bytes);

      size_type sparsity_offset = 0, work_offset = align_work(sparsity_bytes);
      auto add_arg = [&](const member_t& mem, const launch_t& l) {
        const size_type bytes = l.n_items * sizeof(work_t);
        std::memcpy(&slot.sparsity[work_offset], mem.work + l.work, bytes);
        slot.args.emplace_back(l.key, l.a_node, l.b_node, l.s_in, l.result, l.out_arr, work_offset, mem.NA, l.tmp);
        work_offset += align_work(bytes);
        slot.offsets.push_back(slot.offsets.back() + l.n_items);
      };
      /* step 1, with the sparsity of every member */
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        for (const auto& p : member(m).sparsity) {
          std::memcpy(&slot.sparsity[sparsity_offset], p.src, p.size);
          slot.extra_dsts.push_back(p.dst);
          slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
          slot.extra_sizes.push_back(p.size);
          sparsity_offset += p.size;
        }
        add_arg(member(m), member(m).launches[0]);
      }
      const size_type total1 = slot.offsets.back();
      /* step 2 */
      slot.offsets.push_back(0);
      for (std::size_t m = 0; m < nb; ++m) {
        for (std::size_t i = 1; i < member(m).launches.size(); ++i) add_arg(member(m), member(m).launches[i]);
      }
      const size_type total2 = slot.offsets.back();

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, num_args, slot.offsets.size(), pool.device_id, stream);
      launch_multiply_compressed_kernel_batched<T, NDIM>(slot.dev_args, slot.dev_offsets, static_cast<size_type>(nb),
                                                         total1, D, hg, phibar, phi, quad_x, false, K,
                                                         slot.dev_src, stream);
      if (total2 > 0) {
        launch_multiply_compressed_kernel_batched<T, NDIM>(slot.dev_args + nb, slot.dev_offsets + nb + 1, n2,
                                                           total2, D, hg, phibar, phi, quad_x, false, K,
                                                           slot.dev_src, stream);
      }
      pool.mark_submitted(slot, stream);
    }

    /**
     * submit_multiply_compressed_2level_batch_leader for members that packed their own
     * records (see mra/misc/packed_member.h), called with the batch_view of `co_await
     * ttg::device::coop<Key<NDIM>>(key, ref)`: launch group 0 holds step 1 of every member,
     * group 1 step 2. The work items are in the records, at offsets from the region base.
     */
    template <typename T, Dimension NDIM, typename BatchView>
    PackedRecords submit_multiply_compressed_2level_packed_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<MulCompressedBatchArg<T, NDIM>>& registry,
      const Domain<NDIM>& D,
      const concepts::TensorView<2> auto& hg,
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& phi,
      const concepts::TensorView<1> auto& quad_x,
      size_type K)
    {
      using arg_t = MulCompressedBatchArg<T, NDIM>;
      if (!batch.is_leader()) return {};
      BatchRange batch_range("multiply_compressed_2level", batch.size());
      auto& pool = registry.get(ttg::device::current_device());
      return submit_packed_batch<arg_t, 1>(batch, pool, [&](const PackedBatch& b, auto&, ttg::device::Stream stream) {
        for (std::uint32_t g = 0; g < 2; ++g) {
          if (b.total_items[g] == 0) continue;
          launch_multiply_compressed_kernel_batched<T, NDIM>(reinterpret_cast<arg_t*>(b.args[g]), b.offsets[g],
                                                             b.num_args[g], b.total_items[g], D, hg, phibar, phi,
                                                             quad_x, false, K, b.dev, stream);
        }
      });
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

} // namespace mra

#endif // MRA_KERNELS_MULTIPLY_COMPRESSED_H
