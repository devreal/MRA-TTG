#ifndef MRA_KERNELS_FCOEFFS_H
#define MRA_KERNELS_FCOEFFS_H

#include "mra/misc/gl.h"
#include "mra/misc/maxk.h"
#include "mra/misc/types.h"
#include "mra/misc/domain.h"
#include "mra/misc/platform.h"
#include "mra/ops/functions.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/child_slice.h"
#include "mra/functors/functionfunctor.h"
#include "mra/kernels/fcube.h"
#include "mra/kernels/transform.h"
#include "mra/tensor/leafstatus.h"
#include "mra/tensor/sparsity.h"
#include "mra/misc/device_batch_pool.h"
#include <tuple>

namespace mra {

  /* Returns the total size of temporary memory needed for
  * the project() kernel. */
  template<mra::Dimension NDIM>
  SCOPE size_type fcoeffs_tmp_size(size_type K) {
    const size_type K2NDIM = std::pow(K,NDIM);
    const size_type TWOK2NDIM = std::pow(2*K, NDIM);
    return (3*TWOK2NDIM) // workspace, values and r0
         + (NDIM*K2NDIM) // xvec in fcube
         + (NDIM*K)      // x in fcube
         + (2*K2NDIM);   // child_values, r1
  }

  namespace detail {

    template<typename Fn, typename T, Dimension NDIM>
    DEVSCOPE bool fcoeffs_kernel_impl(
      const Domain<NDIM>& D,
      const T* gldata,
      const Fn& f,
      Key<NDIM> key,
      size_type K,
      size_type fnid,
      /* temporaries */
      concepts::TensorView<NDIM> auto& values,
      concepts::TensorView<NDIM> auto& r0,
      concepts::TensorView<NDIM> auto& r1,
      concepts::TensorView<NDIM> auto& child_values,
      concepts::TensorView<2> auto& x_vec,
      concepts::TensorView<2> auto& x,
      T* workspace, /* variable size so pointer only */
      /* constants */
      const concepts::TensorView<2> auto& phibar,
      const concepts::TensorView<2> auto& hgT,
      /* result */
      concepts::TensorView<NDIM> auto& coeffs,
      T thresh,
      T truncate_tol,
      const T* data)
    {

      /* compute all children */
      for (int bid = 0; bid < key.num_children(); bid++) {
        Key<NDIM> child = key.child_at(bid);
        child_values = 0.0; // TODO: needed?
        fcube(D, gldata, f, child, truncate_tol, child_values, K, x, x_vec, data);
        transform(child_values, phibar, r0, workspace);
        auto child_slice = get_child_slice<NDIM>(key, K, bid);
        values(child_slice) = r0;
      }

      T fac = std::sqrt(D.template get_volume<T>()*std::pow(T(0.5),T(NDIM*(1+key.level()))));
      values *= fac;
      // Inlined: filter<T,K,NDIM>(values,r);
      transform(values, hgT, r1, workspace);

      auto child_slice = get_child_slice<NDIM>(key, K, 0);
      auto r_slice = r1(child_slice);
      coeffs = r_slice; // extract sum coeffs
      r_slice = 0.0; // zero sum coeffs so can easily compute norm of difference coeffs
      /* TensorView assignment synchronizes */
      T norm = mra::normf(r1);
      //std::cout << "project norm " << norm << " thresh " << thresh << std::endl;
      bool is_leaf_val = (norm < truncate_tol);
      return is_leaf_val;
    }

    /**
     * The pos-th function computed at node `key` (the pos-th non-zero function of coeffs_view):
     * its coefficients and whether it is a leaf, into result_leaf_info_view. Executed by one
     * block; shared by fcoeffs_kernel and fcoeffs_kernel_batched. tmp: the scratch of the
     * node's computed functions, fcoeffs_tmp_size per function.
     */
    template<typename Fn, typename T, Dimension NDIM>
    DEVSCOPE void fcoeffs_process_one(
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<Fn, 1>& fns,
      const Key<NDIM>& key,
      size_type K,
      T* tmp,
      const concepts::TensorView<2> auto& phibar_view,
      const concepts::TensorView<2> auto& hgT_view,
      concepts::TensorView<NDIM+1> auto& coeffs_view,
      T thresh,
      T truncate_tol,
      const DenseTensorView<LeafStatus, 1>& leaf_info_view,
      DenseTensorView<LeafStatus, 1>& result_leaf_info_view,
      size_type pos,
      const T* data)
    {
      /* set up temporaries once in each block */
      SHARED DenseTensorView<T, NDIM> values, r0, r1, child_values, coeffs;
      SHARED DenseTensorView<T, 2   > x_vec, x;
      SHARED T* workspace;
      SHARED size_type fnid;
      size_type N = fns.dim(0);

      /* Functions excluded from coeffs_view's sparsity host-side (already
       * leaf/invalid, negligible, or refined without coefficients -- see
       * mra/tasks/project.h) never reach here; their result_leaf_info entries
       * are filled host-side. The checks below are kept (redundant, but
       * harmless). */
      // the fnid of this position, searched for by the first warp (the team lead is in it)
      size_type found_fnid = 0;
#ifdef HAVE_DEVICE_ARCH
      if (thread_id() < MRA_WARP_SIZE)
#endif
      {
        found_fnid = find_nth_nonzero_warp(N, pos, coeffs_view);
      }
      if (is_team_lead()) {
        // coeffs_view has exactly n_nonzero non-zero entries, so this always finds a valid
        // function id. The sparsity must not change while the blocks run: the functions that
        // are not leafs are zeroed afterwards (fcoeffs_sparsity_kernel).
        fnid = found_fnid;

        const size_type K2NDIM    = std::pow(K, NDIM);
        const size_type TWOK2NDIM = std::pow(2*K, NDIM);
        T* block_tmp = &tmp[pos*fcoeffs_tmp_size<NDIM>(K)];
        values       = DenseTensorView<T, NDIM>(&block_tmp[0], 2*K);
        r0           = DenseTensorView<T, NDIM>(&block_tmp[TWOK2NDIM], K);
        r1           = DenseTensorView<T, NDIM>(&block_tmp[TWOK2NDIM+K2NDIM], 2*K);
        child_values = DenseTensorView<T, NDIM>(&block_tmp[2*TWOK2NDIM+K2NDIM], K);
        x_vec        = DenseTensorView<T, 2   >(&block_tmp[2*TWOK2NDIM+2*K2NDIM], NDIM, K2NDIM);
        x            = DenseTensorView<T, 2   >(&block_tmp[2*TWOK2NDIM+(NDIM+2)*K2NDIM], NDIM, K);
        workspace    = &block_tmp[2*TWOK2NDIM+(NDIM+2)*K2NDIM+NDIM*K];

        /* carry over leaf info */
        result_leaf_info_view[fnid] = leaf_info_view[fnid];
      }
      SYNCTHREADS();

      auto& f = fns(fnid);
      // if we have seen a leaf for this function, skip and set the status to Invalid
      if (leaf_info_view(fnid) == LeafStatus::Leaf || leaf_info_view(fnid) == LeafStatus::Invalid) {
        if (is_team_lead()) {
          result_leaf_info_view(fnid) = LeafStatus::Invalid;
        }
        return;
      }
      if ((key.level() < initial_level(f))) {
        if (is_team_lead()) {
          result_leaf_info_view(fnid) = LeafStatus::Inner;
        }
        return;
      }
      if (is_negligible<Fn,T,NDIM>(f, D.template bounding_box<T>(key), truncate_tol)) {
        if (is_team_lead()) {
          result_leaf_info_view(fnid) = LeafStatus::Invalid;
        }
        return;
      }
      if (coeffs_view.is_zero(fnid)) {
        return;
      }
      if (is_team_lead()) {
        /* get the coefficient inputs */
        coeffs = coeffs_view(fnid);
      }
      SYNCTHREADS();
      bool is_leaf_val = fcoeffs_kernel_impl(D, gldata, f, key, K, fnid,
                          values, r0, r1, child_values, x_vec, x, workspace,
                          phibar_view, hgT_view, coeffs, thresh, truncate_tol, data);
      if (is_team_lead()) {
        result_leaf_info_view(fnid) = is_leaf_val ? LeafStatus::Leaf : LeafStatus::Inner;
      }
    }

    template<typename Fn, typename T, Dimension NDIM>
    GLOBALSCOPE void
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    fcoeffs_kernel(
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<Fn, 1> fns,
      Key<NDIM> key,
      size_type K,
      T* tmp,
      const concepts::TensorView<2> auto phibar_view,
      const concepts::TensorView<2> auto hgT_view,
      concepts::TensorView<NDIM+1> auto coeffs_view,
      T thresh,
      T truncate_tol,
      const DenseTensorView<LeafStatus, 1> leaf_info_view,
      DenseTensorView<LeafStatus, 1> result_leaf_info_view,
      size_type n_nonzero,
      const T* data)
    {
      for (size_type pos = blockIdx.x; pos < n_nonzero; pos += gridDim.x) {
        fcoeffs_process_one<Fn, T, NDIM>(D, gldata, fns, key, K, tmp, phibar_view, hgT_view, coeffs_view,
                                         thresh, truncate_tol, leaf_info_view, result_leaf_info_view, pos, data);
        SYNCTHREADS(); // the shared temporaries of the next position
      }
    }

    /**
     * After fcoeffs_kernel: zero the coefficients of every function that is not a leaf (only
     * leafs keep coefficients in reconstructed form). fcoeffs_kernel only records the
     * statuses: its blocks find their function as the pos-th non-zero entry of coeffs_view's
     * sparsity, which must not change while they run. Executed by one block, after it on the
     * same stream.
     */
    template<Dimension NDIM>
    GLOBALSCOPE void
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    fcoeffs_sparsity_kernel(
      concepts::TensorView<NDIM+1> auto coeffs_view,
      const DenseTensorView<LeafStatus, 1> result_leaf_info_view,
      size_type N)
    {
      for (size_type fnid = thread_id(); fnid < N; fnid += block_size()) {
        if (result_leaf_info_view(fnid) != LeafStatus::Leaf && coeffs_view.is_nonzero(fnid)) {
          coeffs_view.set_zero(fnid);
        }
      }
    }
  } // namespace detail

  /**
   * Fcoeffs used in project
   */
  template<typename Fn, typename T, mra::Dimension NDIM>
  void submit_fcoeffs_kernel(
      const mra::Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<Fn, 1>& fns,
      const mra::Key<NDIM>& key,
      size_type K,
      T* tmp,
      const concepts::TensorView<2> auto& phibar_view,
      const concepts::TensorView<2> auto& hgT_view,
      concepts::TensorView<NDIM+1> auto& coeffs_view,
      T thresh,
      T truncate_tol,
      const DenseTensorView<LeafStatus, 1>& leaf_info_view,
      DenseTensorView<LeafStatus, 1>& result_leaf_info_view,
      size_type n_nonzero,
      const T* data, // the functors' data (see mra::make_project), nullptr for none
      ttg::device::Stream stream)
#if !defined(MRA_HAVE_KERNEL_DEFINITIONS)
  // the kernel evaluates the user's functor: compiled by nvcc/hipcc, or explicitly instantiated
  // in the library for its functors (src/kernels/fcoeffs.cc)
  ;
#else
  {
    /**
     * Launch the kernel with KxKxK threads in each of the n_nonzero blocks.
     * Computation on functions is embarassingly parallel and no
     * synchronization is required.
     */
    // as many threads as the 2K-cubes of the transforms take (max_thread_dims(K) is K*K, 36 at
    // K = 6: each thread would evaluate the functor at many points, which is slow for an
    // expensive functor, e.g. a potential summed over many atoms)
    Dim3 thread_dims = max_thread_dims(2*K);

    auto smem_size = transform_shmem_size<T, NDIM>(2*K);
    //CONFIGURE_KERNEL((detail::fcoeffs_kernel<Fn, T, NDIM>), smem_size);
    /* launch one block per non-zero function */
    CALL_KERNEL(detail::fcoeffs_kernel, n_nonzero, thread_dims, smem_size, stream,
      (D, gldata, fns, key, K, tmp,
       phibar_view, hgT_view, coeffs_view,
       thresh, truncate_tol, leaf_info_view, result_leaf_info_view, n_nonzero, data));
    checkSubmit();
    /* then zero the functions that are not leafs, ordered after the blocks above by the stream */
    CALL_KERNEL(detail::fcoeffs_sparsity_kernel<NDIM>, 1, thread_dims, 0, stream,
      (coeffs_view, result_leaf_info_view, fns.dim(0)));
    checkSubmit();
  }
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the projection (mra::make_project), used by ttg::device::coop()/
   * TT::set_batch_matcher(): the functors' data, the domain and the quadrature data are the
   * same for every node of the TT; the node's functions, coefficients, leaf statuses, scratch
   * and truncation tolerance travel per member. The combined launch is flattened over the sum
   * of each member's computed functions; a second launch (one block per member) zeroes the
   * functions that are not leafs, as fcoeffs_sparsity_kernel does for one node.
   */
  namespace detail {

    template <typename Fn, typename T, Dimension NDIM>
    using FcoeffsBatchArg = std::tuple<
      Key<NDIM>,                       // key
      DenseTensorView<Fn, 1>,          // the functors of the node's functions
      SparseTensorView<T, NDIM+1>,     // coefficients (non-zero: the computed functions)
      DenseTensorView<LeafStatus, 1>,  // the parent's leaf statuses
      DenseTensorView<LeafStatus, 1>,  // the node's leaf statuses (result)
      T*,                              // scratch, fcoeffs_tmp_size per computed function
      T                                // truncation tolerance at the node
    >;

    template <typename Fn, typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void fcoeffs_kernel_batched(
      FcoeffsBatchArg<Fn, T, NDIM>* args, // device ptr, size == num_members
      const size_type* member_offsets,    // device ptr, size == num_members+1
      size_type num_members,
      size_type total_nonzero,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2> phibar_view,
      const DenseTensorView<T, 2> hgT_view,
      size_type K,
      T thresh,
      const T* data)
    {
      SHARED size_type member;
      SHARED size_type local_pos;
      for (size_type pos = blockIdx.x; pos < total_nonzero; pos += gridDim.x) {
        if (is_team_lead()) {
          member = find_member_for_pos(member_offsets, num_members, pos, &local_pos);
        }
        SYNCTHREADS();
        auto& arg = args[member];
        fcoeffs_process_one<Fn, T, NDIM>(D, gldata, std::get<1>(arg), std::get<0>(arg), K, std::get<5>(arg),
                                         phibar_view, hgT_view, std::get<2>(arg), thresh, std::get<6>(arg),
                                         std::get<3>(arg), std::get<4>(arg), local_pos, data);
        SYNCTHREADS(); // member/local_pos and the shared temporaries of the next position
      }
    }

    /// fcoeffs_sparsity_kernel for every member of a batch, one block per member
    template <typename Fn, typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void fcoeffs_sparsity_kernel_batched(
      FcoeffsBatchArg<Fn, T, NDIM>* args,
      size_type num_members)
    {
      for (size_type m = blockIdx.x; m < num_members; m += gridDim.x) {
        auto& arg = args[m];
        auto& coeffs_view = std::get<2>(arg);
        const auto& result_leaf_info_view = std::get<4>(arg);
        const size_type N = std::get<1>(arg).dim(0);
        for (size_type fnid = thread_id(); fnid < N; fnid += block_size()) {
          if (result_leaf_info_view(fnid) != LeafStatus::Leaf && coeffs_view.is_nonzero(fnid)) {
            coeffs_view.set_zero(fnid);
          }
        }
      }
    }

    /// launches fcoeffs_kernel_batched and fcoeffs_sparsity_kernel_batched on the marshalled
    /// batch (see submit_fcoeffs_batch_leader)
    template <typename Fn, typename T, Dimension NDIM>
    void launch_fcoeffs_kernel_batched(
      FcoeffsBatchArg<Fn, T, NDIM>* args,
      const size_type* member_offsets,
      size_type num_members,
      size_type total_nonzero,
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
      // as many threads as the 2K-cubes of the transforms take (max_thread_dims(K) is K*K, 36 at
    // K = 6: each thread would evaluate the functor at many points, which is slow for an
    // expensive functor, e.g. a potential summed over many atoms)
    Dim3 thread_dims = max_thread_dims(2*K);
      auto smem_size = transform_shmem_size<T, NDIM>(2*K);
      if (total_nonzero > 0) {
        CALL_KERNEL((fcoeffs_kernel_batched<Fn, T, NDIM>), total_nonzero, thread_dims, smem_size, stream,
                    (args, member_offsets, num_members, total_nonzero, D, gldata, phibar_view, hgT_view,
                     K, thresh, data));
        checkSubmit();
      }
      CALL_KERNEL((fcoeffs_sparsity_kernel_batched<Fn, T, NDIM>), num_members, thread_dims, 0, stream,
                  (args, num_members));
      checkSubmit();
    }
#else
    ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

    /**
     * Called by every member of a batch with the batch_view returned by its
     * `co_await ttg::device::coop<Key<NDIM>>(key, fn_view, coeffs_view, leaf_info_view,
     * result_leaf_info_view, tmp, truncate_tol, coeffs, n_nonzero)`; the leader marshals every
     * member and submits one combined launch. The sparsity of each member's coefficients is
     * copied to its device buffer as part of the single H2D copy of the batch.
     * total_functions bounds the sparsity staging.
     */
    template <typename Fn, typename T, Dimension NDIM, typename BatchView>
    void submit_fcoeffs_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<FcoeffsBatchArg<Fn, T, NDIM>>& registry,
      const Domain<NDIM>& D,
      const T* gldata,
      const DenseTensorView<T, 2>& phibar_view,
      const DenseTensorView<T, 2>& hgT_view,
      size_type K,
      T thresh,
      const T* data,
      size_type total_functions)
    {
      using arg_t = FcoeffsBatchArg<Fn, T, NDIM>;
      if (!batch.is_leader()) return;
      BatchRange batch_range("project", batch.size());

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);
      const std::size_t max_batch = registry.get_max_batch_size();
      auto& slot = pool.acquire(max_batch, max_batch + 1, max_batch * total_functions);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();

      size_type total_sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) total_sparsity_bytes += batch[m].template get<1>().dim(0);
      slot.sparsity.resize(total_sparsity_bytes);

      size_type sparsity_offset = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        const size_type m_N = batch[m].template get<1>().dim(0);
        auto& m_coeffs = batch[m].template get<7>();
        sparsity_to_bytes(m_coeffs.sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset]), m_N);
        slot.extra_dsts.push_back(const_cast<T*>(m_coeffs.buffer().device_ptr_on(device)));
        slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
        slot.extra_sizes.push_back(m_N);
        sparsity_offset += m_N;
        slot.args.emplace_back(batch[m].template get<0>(), batch[m].template get<1>(), batch[m].template get<2>(),
                               batch[m].template get<3>(), batch[m].template get<4>(), batch[m].template get<5>(),
                               batch[m].template get<6>());
        slot.offsets[m + 1] = slot.offsets[m] + batch[m].template get<8>();
      }
      const size_type total_nonzero = slot.offsets[nb];

      auto stream = ttg::device::current_stream();
      submit_grouped_copy<arg_t>(slot, nb, slot.offsets.size(), pool.device_id, stream);
      launch_fcoeffs_kernel_batched<Fn, T, NDIM>(slot.dev_args, slot.dev_offsets, static_cast<size_type>(nb),
                                                 total_nonzero, D, gldata, phibar_view, hgT_view, K, thresh,
                                                 data, stream);
      pool.mark_submitted(slot, stream);
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

} // namespace mra

#endif // MRA_KERNELS_FCOEFFS_H
