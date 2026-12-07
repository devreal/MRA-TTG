#ifndef MRA_TASKS_RECONSTRUCT_H
#define MRA_TASKS_RECONSTRUCT_H

#include <ttg.h>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <iostream>
#include "mra/kernels.h"
#include "mra/misc/device_wait.h"
#include "mra/misc/batch_size.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/domain.h"
#include "mra/misc/options.h"
#include "mra/misc/functiondata.h"
#include "mra/misc/functionset.h"
#include "mra/tensor/tensor.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/functionnode.h"
#include "mra/tensor/functionnorm.h"
#include "mra/functors/gaussian.h"
#include "mra/functors/functionfunctor.h"

#include <ttg/serialization/backends.h>
#include <ttg/serialization/std/array.h>

namespace mra{
namespace detail {
  /**
   * Top-down traversal of a compressed tree, shared by make_reconstruct and
   * make_nonstandard. Each node combines its own coefficients with the scaling
   * coefficients from its parent into [s|d] and unfilters that into its children.
   *  - ToNS == false: emits the reconstructed leaves on `out`.
   *  - ToNS == true: emits [s|d], the node's non-standard block, on `out` for every
   *    internal node, which is what make_compress(is_ns = true) produces from the
   *    reconstructed tree, without the bottom-up pass. Leaves are not emitted, and the
   *    scaling coefficients of leaf children are not computed.
   */
  template <bool ToNS, typename T, mra::Dimension NDIM, typename FunctionSetT, typename ProcMap, typename DeviceMap>
  auto make_reconstruct_impl(
    const std::shared_ptr<FunctionSetT>& fns,
    const std::size_t K,
    bool accumulate_NS,
    const mra::FunctionData<T, NDIM>& functiondata,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in,
    ttg::Edge<mra::Key<NDIM>, std::conditional_t<ToNS, mra::FunctionsCompressedNode<T, NDIM>,
                                                       mra::FunctionsReconstructedNode<T, NDIM>>> out,
    const std::string& name,
    ProcMap procmap,
    DeviceMap devicemap,
    std::optional<ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>>> norms_out = std::nullopt)
  {
    /* with norms_out (make_nonstandard only, batched): the norm of each function of every
     * non-standard node sent on `out`, computed by the kernel that forms the node, sent at its
     * key (an empty tensor with an empty node), as make_convolution's norm task would */
    const bool with_norms = norms_out.has_value();
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> norms_edge = with_norms ? *norms_out
                                                                              : ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>>();
#ifdef MRA_ENABLE_HOST
    const bool device_batching = false;
#else
    const bool device_batching = mra::batching_enabled();
#endif
    if (with_norms && (!ToNS || !device_batching)) {
      throw std::runtime_error(name + ": norms of the non-standard nodes need make_nonstandard and batching on a device");
    }
    // Batching is controlled process-wide via mra::set_batch_size(), not per
    // call here -- see mra/misc/batch_size.h. Read once, at graph-construction
    // time: this bakes the decision into do_reconstruct/its matcher below, so
    // calling set_batch_size() again after this graph exists has no effect on it.
    const std::size_t max_batch_size = mra::get_batch_size();
    const bool enable_reconstruct_batching = mra::batching_enabled();
    // Total function count across the whole FunctionSet -- fixed for this
    // operation's entire run (unlike a single node's N, which varies with
    // key.group()). Used to size the batch leader's sparsity-byte staging
    // buffer to a fixed upper bound so it never needs to grow after its
    // first allocation.
    const size_type total_functions = fns->num_functions();

#ifndef MRA_ENABLE_HOST
    // reconstruct's only "operator data" is hg, a single two-scale filter
    // matrix from FunctionData that never varies by level or position (see
    // mra/kernels/reconstruct.h's batching-support comment) -- so, like
    // compress, batching here is unrestricted from the start.
    std::shared_ptr<detail::GroupedBatchPoolRegistry<detail::ReconstructBatchArg<T, NDIM>>> reconstruct_pool;
    if (enable_reconstruct_batching) {
      reconstruct_pool = detail::shared_pool_registry<detail::ReconstructBatchArg<T, NDIM>>(mra::get_batch_size());
    }
#else
    // GroupedBatchPoolRegistry only exists on device builds; this placeholder only
    // exists so the (shared host/device) do_reconstruct lambda below can
    // unconditionally list reconstruct_pool in its capture list -- it is
    // never accessed on host builds.
    std::nullptr_t reconstruct_pool = nullptr;
#endif // MRA_ENABLE_HOST

    ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T,NDIM>> S("S");  // passes scaling functions down
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T,NDIM>> P("Primer"); // primer for root

    auto primer = [&, fns, name](const mra::Key<NDIM>& key,
                                 const mra::FunctionsCompressedNode<T, NDIM>& node) -> TASKTYPE {
      //std::cout << name << " primer " << key << std::endl;
      if (key.level() == 0) {
        /* root node: need to send an empty node as the parent to do_reconstruct */
        size_type N = fns->num_functions(key);
        auto r_empty = mra::FunctionsReconstructedNode<T,NDIM>(key, N);
        r_empty.set_all_leaf(LeafStatus::Inner);
#ifndef MRA_ENABLE_HOST
        co_await ttg::device::send<0>(key, std::move(r_empty));
#else
        ttg::send<0>(key, std::move(r_empty));
#endif
      }
    };

    auto p = ttg::make_tt<Space>(std::move(primer), ttg::edges(in), edges(P), "primer");

    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) p->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) p->set_devicemap(devicemap);

    auto do_reconstruct = [&, fns, K, accumulate_NS, name, enable_reconstruct_batching, reconstruct_pool, total_functions, with_norms](const mra::Key<NDIM>& key,
                                            const mra::FunctionsCompressedNode<T, NDIM>& node,
                                            const mra::FunctionsReconstructedNode<T, NDIM>& from_parent) -> TASKTYPE {
      size_type N = fns->num_functions(key);
      const auto& hg = functiondata.get_hg();
      mra::KeyChildren<NDIM> children(key);

      //std::cout << name << " " << key << " node " << node << " from_parent " << from_parent << std::endl;

      //std::cout << name << " " << key << " node norm " << normf(node.coeffs().current_view()) << " from_parent norm " << normf(from_parent.coeffs().current_view())  << std::endl;
#ifndef MRA_ENABLE_HOST
      // forward() returns a vector that we can push into
      auto sends = ttg::device::forward();
      auto do_send = [&]<std::size_t I, typename S>(auto& child, S&& node) {
            sends.push_back(ttg::device::send<I>(child, std::forward<S>(node)));
      };
#else
      auto do_send = []<std::size_t I, typename S>(auto& child, S&& node) {
        ttg::send<I>(child, std::forward<S>(node));
      };
#endif // MRA_ENABLE_HOST

      // array of child nodes
      std::array<mra::FunctionsReconstructedNode<T,NDIM>, mra::Key<NDIM>::num_children()> r_arr;
      std::array<SparsityInfo, mra::Key<NDIM>::num_children()> child_sparsity_arr;
      for (auto it=children.begin(); it!=children.end(); ++it) {
        const mra::Key<NDIM> child= *it;
        auto& r = r_arr[it.index()];
        r = mra::FunctionsReconstructedNode<T,NDIM>(child, N);

        child_sparsity_arr[it.index()] = SparsityInfo(N, SparsityInfo::InitType::AllZero); // start with all zero, we'll set the non-zero ones as we go
        // collect leaf information
        for (std::size_t i = 0; i < N; ++i) {
          //std::cout << name << " " << key << " child " << child << " function " << i
          //          << " from_parent is_invalid " << from_parent.is_invalid(i)
          //          << " from_parent is_leaf " << from_parent.is_leaf(i)
          //          << " node is_child_leaf " << node.is_child_leaf(i, *it)
          //          << std::endl;
          if (from_parent.is_invalid(i) || from_parent.is_leaf(i)) {
            //std::cout << name << " " << key << " child " << child << " function " << i
            //          << " from_parent is_invalid " << from_parent.is_invalid(i)
            //          << " or leaf " << from_parent.is_leaf(i) << " so child is invalid" << std::endl;
            r.set_leaf(i, LeafStatus::Invalid); // parent is invalid, so the child must be too
          //} else if (node.is_zero(i)) {
          //  std::cout << name << " " << key << " child " << child << " function " << i
          //            << " node is zero so child is invalid" << std::endl;
          //  // parent is a leaf and the compressed node is zero, so the child must be a invalid
          //  r.set_leaf(i, LeafStatus::Invalid); // node is zero, so the child must be a leaf (but not necessarily invalid)
          } else if (node.is_child_leaf(i, *it)) {
            //std::cout << name << " " << key << " child " << child << " function " << i
            //          << " node is child leaf so child is leaf" << std::endl;
            // parent is not a leaf/invalid, the compressed node has coefficients, and its child is empty, so we are the leaf
            r.set_leaf(i, LeafStatus::Leaf);
            // the non-standard form has no leaves, so their coefficients are not needed
            if constexpr (!ToNS) child_sparsity_arr[it.index()].set_nonzero(i);
          } else {
            //std::cout << name << " " << key << " child " << child << " function " << i
            //          << " child is inner" << std::endl;
            // parent is not a leaf/invalid and the compressed node is not empty, so we are the inner node
            r.set_leaf(i, LeafStatus::Inner);
            child_sparsity_arr[it.index()].set_nonzero(i);
          }
        }
        /**
         * Sanity check: if this is the last node in reconstructed form then the child of the compressed node must be empty.
         * TOOD: Is this sanity check valid? It appears that convolution may produce empty compressed nodes with non-empty children...
         */
        if (r.is_all_leaf_or_invalid()) {
          //assert(node.is_child_empty(*it) &&
          //       "if a reconstructed child is all leaf or invalid, the corresponding compressed node child should be empty");
        }
      }

#if 0
      if (node.empty() && from_parent.empty()) {
        //std::cout << "reconstruct " << key << " node and parent empty " << std::endl;
        /* both the node and the parent are empty so we can shortcut with empty results */
        for (auto it=children.begin(); it!=children.end(); ++it) {
          const mra::Key<NDIM> child= *it;
          auto& r = r_arr[it.index()];
          if (r.is_all_leaf_or_invalid()) {
            do_send.template operator()<1>(child, std::move(r));
          } else {
            do_send.template operator()<0>(child, std::move(r));
          }
        }
#ifndef MRA_ENABLE_HOST
        // won't return
        co_await std::move(sends);
        assert(0);
#else  // MRA_ENABLE_HOST
        return; // we're done
#endif // MRA_ENABLE_HOST
      }
#endif // 0

      /**
       * once we are here we know we need to invoke the reconstruct kernel
       * TODO: skip the kernel if the node and from_parent are both empty. We will just pass down empty child nodes in that case.
       */

      /**
       * The result that contains the coefficients of leaf nodes only.
       * We cannot forward the full child nodes because they might contain coefficients
       * for non-leaf nodes that we don't want to leave the reconstruct operation.
       */
      mra::FunctionsReconstructedNode<T,NDIM> result(key, N);
      // the non-standard node [s|d], only produced if ToNS
      mra::FunctionsCompressedNode<T,NDIM> ns(key, N);
      // the norms of ns's functions (with_norms)
      mra::DenseTensor<T, 1> ns_norms;
      T* ns_norms_ptr = nullptr;
      if constexpr (!ToNS) {
        SparsityInfo sparsity(N, SparsityInfo::InitType::AllZero); // start with all zero, we'll set the non-zero ones as we go
        for (std::size_t i = 0; i < N; ++i) {
          if (from_parent.is_leaf(i)) {
            // leafs are nonzero
            sparsity.set_nonzero(i);
          }
        }
        result.allocate(sparsity, K, ttg::scope::Allocate);
        mra::apply_leaf_info(result, from_parent);
      } else {
        /**
         * Functions for which this node is internal, as in make_compress(is_ns = true), which
         * only produces coefficients where a child holds some. At inner nodes from_parent is
         * non-zero for these, so the kernel's work sparsity (node or from_parent) covers them.
         */
        SparsityInfo sparsity(N, SparsityInfo::InitType::AllZero);
        for (std::size_t i = 0; i < N; ++i) {
          if (from_parent.leaf_status(i) == LeafStatus::Inner && (!node.is_zero(i) || !from_parent.is_zero(i))) {
            sparsity.set_nonzero(i);
          }
        }
        ns.allocate(sparsity, K, ttg::scope::Allocate);
        ns.set_ns(true);
        if (with_norms && !ns.empty()) {
          /* host memory only: the kernel writes the norms there (see ReconstructBatchArg) */
          ns_norms = mra::DenseTensor<T, 1>(N, ttg::scope::SyncIn);
          ns_norms_ptr = ns_norms.buffer().host_ptr();
          std::fill(ns_norms_ptr, ns_norms_ptr + N, T(0));
        }
        // a child of the non-standard tree is a leaf for every function it is not internal for
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t c = 0; c < mra::Key<NDIM>::num_children(); ++c) {
            ns.set_child_leaf(i, c, ns.is_zero(i) || r_arr[c].leaf_status(i) != LeafStatus::Inner);
          }
        }
      }

      /* populate the vector of r's
      * TODO: TTG/PaRSEC supports only a limited number of inputs so for higher dimensions
      *       we may have to consolidate the r's into a single buffer and pick them apart afterwards.
      *       That will require the ability to ref-count 'parent buffers'. */
      for (int i = 0; i < key.num_children(); ++i) {
        r_arr[i].allocate(child_sparsity_arr[i], K, ttg::scope::Allocate);
      }

      // Work sparsity for this node: the kernel must visit fnid whenever ANY
      // of node/from_parent (value sparsity: does this function have
      // non-zero coefficients here) OR result/r_arr[0..7] (status-based
      // sparsity: result is non-zero iff from_parent.is_leaf(i), each
      // r_arr[c] is non-zero iff from_parent is Inner for that child) is
      // non-zero. result/r_arr's criteria are independent of node/from_parent's
      // *value* sparsity -- a leaf or inner position can have an exactly-zero
      // coefficient and still need its output slot populated -- so folding
      // only node/from_parent in here (as this used to) leaves some of
      // result/r_arr's allocated slots outside the launch's own coverage,
      // hence never visited/written (see reconstruct_verify_sparsity_kernel's
      // "outside union" check in mra/kernels/reconstruct.h). Must run after
      // result/r_arr are allocated (above), since it needs their sparsity.
      SparsityInfo work_sparsity(N, SparsityInfo::InitType::AllZero);
      [&]<std::size_t... Is>(std::index_sequence<Is...>){
        work_sparsity.nonzero_if_any(node, from_parent, result, r_arr[Is]...);
      }(std::make_index_sequence<mra::Key<NDIM>::num_children()>{});
      const size_type n_nonzero = work_sparsity.count_nonzero();
      // When batching, submit_reconstruct_kernel_batched's own occupancy-
      // capped scratch pool (GroupedBatchPool::ensure_scratch) supplies every
      // member's real per-block scratch -- no per-task buffer is needed at
      // all in that case, so tmp_size is 0 and tmp_scratch is never
      // allocated. The unbatched fallback (host, or batching disabled at
      // runtime) still needs the full size, since it's the only thing
      // submit_reconstruct_kernel uses as scratch.
#ifndef MRA_ENABLE_HOST
      const std::size_t tmp_size = enable_reconstruct_batching ? 0
                                                                : reconstruct_tmp_size<NDIM>(K)*n_nonzero;
#else
      const std::size_t tmp_size = reconstruct_tmp_size<NDIM>(K)*n_nonzero;
#endif
      ttg::Buffer<T, DeviceAllocator<T>> tmp_scratch;
      if (tmp_size > 0) tmp_scratch.reset(tmp_size, ttg::scope::Allocate);


      // compute norms
      auto norms = [&]<std::size_t... Is>(std::index_sequence<Is...>){
        return FunctionNorms(name, node, from_parent, r_arr[Is]...);
      }(std::make_index_sequence<mra::Key<NDIM>::num_children()>{});

#ifndef MRA_ENABLE_HOST
      /* batched, this worker packs the member's record (see mra/misc/packed_member.h): its
       * argument and the sparsity bytes of the outputs */
      std::optional<detail::PackedMemberBuilder<detail::ReconstructBatchArg<T, NDIM>>> packer;
      if (enable_reconstruct_batching && detail::pack_members_on_workers()) {
        using arg_t = detail::ReconstructBatchArg<T, NDIM>;
        auto& b = packer.emplace();
        /* the views as current_view() makes them; point() replaces their host addresses by
         * offsets into buffers, completed on the device */
        auto tensor_field = [&](arg_t& a, auto& view, const auto& tensor) {
          if (tensor.buffer().size() == 0) {
            view.storage_ref() = nullptr;
          } else {
            b.point(a, view, b.buffer(tensor.buffer()), 0);
          }
        };
        /* structural N, as submit_reconstruct_batch_leader takes it */
        const size_type n = result.empty() ? ns.coeffs().dim(0) : result.coeffs().dim(0);
        auto push_sparsity = [&](const auto& coeffs) {
          if (coeffs.buffer().size() == 0) return;
          auto [off, bytes] = b.payload(n);
          detail::sparsity_to_bytes(coeffs.sparsity(), reinterpret_cast<detail::SparsityState*>(bytes), n);
          b.copy(off, n, b.buffer(coeffs.buffer()), 0);
        };
        for (std::size_t c = 0; c < mra::Key<NDIM>::num_children(); ++c) push_sparsity(r_arr[c].coeffs());
        if (!result.empty()) push_sparsity(result.coeffs());
        if (!ns.empty()) push_sparsity(ns.coeffs());
        auto r_views = [&]<std::size_t... Is>(std::index_sequence<Is...>){
          return std::array{(r_arr[Is].coeffs().current_view())...};
        }(std::make_index_sequence<mra::Key<NDIM>::num_children()>{});
        b.add_arg(0, n_nonzero,
                  arg_t(key, node.coeffs().current_view(), from_parent.coeffs().current_view(), r_views,
                        result.coeffs().current_view(), ns.coeffs().current_view(), n, ns_norms_ptr),
                  [&](arg_t& a) {
                    tensor_field(a, std::get<1>(a), node.coeffs());
                    tensor_field(a, std::get<2>(a), from_parent.coeffs());
                    for (std::size_t c = 0; c < mra::Key<NDIM>::num_children(); ++c) {
                      tensor_field(a, std::get<3>(a)[c], r_arr[c].coeffs());
                    }
                    tensor_field(a, std::get<4>(a), result.coeffs());
                    tensor_field(a, std::get<5>(a), ns.coeffs());
                  });
        b.finalize();
      }

      // pick apart the array of r's into individual buffers for the kernel
      auto inputs = [&]<std::size_t... Is>(std::index_sequence<Is...>){
        return ttg::device::Input(hg.buffer(), (r_arr[Is].coeffs().buffer())...);
      }(std::make_index_sequence<mra::Key<NDIM>::num_children()>{});
      if (tmp_size > 0) inputs.add(tmp_scratch);
      if (!node.empty()) inputs.add(node.coeffs().buffer());
      if (!result.empty()) inputs.add(result.coeffs().buffer());
      if (!from_parent.empty()) inputs.add(from_parent.coeffs().buffer());
      if (!ns.empty()) inputs.add(ns.coeffs().buffer());
      if (!norms.buffer().empty()) inputs.add(norms.buffer());
      /* select a device */
      co_await ttg::device::select(inputs);
#endif


      // pick apart the std::array
      auto r_ptrs = [&]<std::size_t... Is>(std::index_sequence<Is...>){
                        return std::array{(r_arr[Is].coeffs().current_view())...};
                      }(std::make_index_sequence<mra::Key<NDIM>::num_children()>{});
      auto node_view = node.coeffs().current_view();
      auto hg_view = hg.current_view();
      auto from_parent_view = from_parent.coeffs().current_view();
      auto result_view = result.coeffs().current_view();
      auto ns_view = ns.coeffs().current_view();
      // DEBUG: compare node's host-tracked sparsity (RangeSparsityBase,
      // set at allocation/producer time) against node_view's device-side
      // inline bitmap, right after select() and before coop() ever runs --
      // i.e. before batching could have any opportunity to touch it.
#if defined(MRA_CHECK_NORMS)
      if (!node.empty() && node_view.storage() != nullptr) {
        static std::mutex dbg_mtx_pre;
        std::lock_guard<std::mutex> lg(dbg_mtx_pre);
        cudaDeviceSynchronize();
        std::vector<unsigned char> devbytes(N);
        cudaMemcpy(devbytes.data(), node_view.storage(), N, cudaMemcpyDeviceToHost);
        size_type dev_nz = 0;
        for (size_type i = 0; i < N; ++i) if (devbytes[i] & 1) ++dev_nz;
        size_type host_nz = node.sparsity().count_nonzero();
        if (dev_nz != host_nz) {
          std::ostringstream oss;
          oss << "RECONSTRUCT-PRE-COOP MISMATCH key=" << key << " N=" << N
              << " node_view.storage()=" << (void*)node_view.storage()
              << " host_nz=" << host_nz << " dev_nz=" << dev_nz
              << " dev_bytes=[";
          for (size_type i = 0; i < N; ++i) oss << (unsigned)devbytes[i] << (i+1<N?",":"");
          oss << "]\n";
          std::cout << oss.str() << std::flush;
        }
      }
#endif // MRA_CHECK_NORMS
#ifndef MRA_ENABLE_HOST
      if (packer) {
        const detail::PackedMemberRef& ref = packer->resolve();
        auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(key, ref);
        /* the leader frees the members' records once its stream work completed */
        auto batch_records = detail::submit_reconstruct_packed_leader<T, NDIM>(batch, *reconstruct_pool, K,
                                                                              accumulate_NS, hg_view);
        if (!batch_records.empty()) sends.push_back(detail::release_on_complete(std::move(batch_records)));
      } else if (enable_reconstruct_batching) {
        // key travels through coop() since reconstruct_kernel_impl reads
        // key.level() -- see the batching-support comment in
        // kernels/reconstruct.h. node_view/from_parent_view/r_ptrs/result_view
        // keep the exact roles submit_reconstruct_kernel uses below.
        // r_arr/result (the real tensors, not just their views) travel
        // through too, so the batch leader can read their sparsity and
        // aggregate every member's bytes into one pinned buffer + one H2D
        // copy instead of each member pushing its own via SparsityManager here.
        // n_nonzero (this member's own, computed above independent of
        // batching) travels through as well, so the leader can flatten
        // every member's own non-zero work items into one combined 1D
        // launch (see submit_reconstruct_batch_leader).
        auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(key, node_view,
                                                                from_parent_view, r_ptrs, result_view,
                                                                r_arr, result, n_nonzero, ns_view, ns, ns_norms_ptr);
        // followers: the leader's batched launch already wrote our slice of r_arr/result.
        detail::submit_reconstruct_batch_leader<T, NDIM>(batch, *reconstruct_pool, K, accumulate_NS, hg_view, total_functions);
      } else
#endif // MRA_ENABLE_HOST
      {
        if constexpr (ToNS) {
          auto sparseman = make_sparsity_manager(r_arr, ns);
          sparseman.populate_device_sparsity();
        } else {
          auto sparseman = make_sparsity_manager(r_arr, result);
          sparseman.populate_device_sparsity();
        }
        submit_reconstruct_kernel(key, N, n_nonzero, K, accumulate_NS, node_view, hg_view, from_parent_view,
                                  r_ptrs, result_view, ns_view, tmp_scratch.current_device_ptr(),
                                  ttg::device::current_stream());
      }

#ifdef MRA_CHECK_NORMS
      norms.compute();
#ifndef MRA_ENABLE_HOST
    /* wait for norms to come back and verify */
      co_await ttg::device::wait(norms.buffer());
#endif // MRA_ENABLE_HOST
      norms.verify();
#endif // MRA_CHECK_NORMS

#if !defined(MRA_ENABLE_HOST) && !defined(MRA_CHECK_NORMS)
      /* make_nonstandard: the sends are prepared once the batch completed, on a worker rather
       * than by the device scheduler (see MRA_WAIT_FINAL); its outputs stay on the device (the
       * norms are host memory written by the kernel). make_reconstruct's leaves may go to a
       * host consumer, which wait_final would make push them out, so it does not wait. */
      if constexpr (ToNS) {
        MRA_WAIT_FINAL();
      }
#endif

      // send result to the output
      //std::cout << name << " " << key << " result " << result << std::endl;
      if constexpr (ToNS) {
        do_send.template operator()<1>(key, std::move(ns));
        if (with_norms) do_send.template operator()<2>(key, std::move(ns_norms));
      } else {
        do_send.template operator()<1>(key, std::move(result));
      }

      /**
       * For each child, either recurse down (if there not all nodes are leaf/invalid) or send to the output (if they are all leaf/invalid).
       * Note that we have to wait until the end to send to the output because we need to have the full child node ready to determine if it's all leaf/invalid or not.
       */
      for (auto it=children.begin(); it!=children.end(); ++it) {
        const mra::Key<NDIM> child= *it;
        mra::FunctionsReconstructedNode<T,NDIM>& r = r_arr[it.index()];
        r.key() = child;
        //std::cout << name << " " << key << " child " << r << std::endl;
        if (r.is_all_leaf_or_invalid()) {
          // if the child is all leaf or invalid then we can send it directly to the output
          // (leaves are not part of the non-standard form)
          if constexpr (!ToNS) do_send.template operator()<1>(child, std::move(r));
        } else {
          // recurse down
          do_send.template operator()<0>(child, std::move(r));
        }
      }
#ifndef MRA_ENABLE_HOST
      co_await std::move(sends);
#endif // MRA_ENABLE_HOST
    };


    auto s = ttg::make_tt<Space>(std::move(do_reconstruct),
                                 ttg::edges(in, ttg::fuse(S, P)), // inputs
                                 ttg::edges(S, out, norms_edge),  // outputs
                                 name, {"input", "s/p"}, {"s", "output", "norms"});

    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) s->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) s->set_devicemap(devicemap);

#ifndef MRA_ENABLE_HOST
    if (enable_reconstruct_batching) {
      s->set_batch_matcher(
          [](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; },
          max_batch_size);
    }
#endif // MRA_ENABLE_HOST

    /* assemble the Reconstruct TTG */
    auto ins = std::make_tuple(s->template in<0>(), s->template in<0>());
    auto outs = std::make_tuple(s->template out<0>());
    std::vector<std::unique_ptr<ttg::TTBase>> ops(2);
    ops[0] = std::move(s);
    ops[1] = std::move(p);

    return ttg::make_ttg(std::move(ops), std::move(ins), std::move(outs), std::string(name));
  }
} // namespace detail

  template <typename T, mra::Dimension NDIM, typename FunctionSetT, typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_reconstruct(
    const std::shared_ptr<FunctionSetT>& fns,
    const std::size_t K,
    bool accumulate_NS,
    const mra::FunctionData<T, NDIM>& functiondata,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> out,
    const std::string& name = "reconstruct",
    ProcMap procmap = {},
    DeviceMap devicemap = {})
  {
    return detail::make_reconstruct_impl<false>(fns, K, accumulate_NS, functiondata, std::move(in), std::move(out),
                                                name, std::move(procmap), std::move(devicemap));
  }

  /**
   * Converts a compressed (standard form) tree into non-standard form in a single top-down
   * pass, producing the same tree as make_reconstruct followed by make_compress(is_ns = true).
   * With norms (needs batching), the norm of each function of every node sent on `out` is sent
   * at its key (an empty tensor with an empty node), computed by the kernel that forms the
   * node: what make_convolution would otherwise compute in a task of its own (its norms_in).
   */
  template <typename T, mra::Dimension NDIM, typename FunctionSetT, typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_nonstandard(
    const std::shared_ptr<FunctionSetT>& fns,
    const std::size_t K,
    const mra::FunctionData<T, NDIM>& functiondata,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> out,
    const std::string& name = "nonstandard",
    ProcMap procmap = {},
    DeviceMap devicemap = {},
    std::optional<ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>>> norms = std::nullopt)
  {
    return detail::make_reconstruct_impl<true>(fns, K, false, functiondata, std::move(in), std::move(out),
                                               name, std::move(procmap), std::move(devicemap), std::move(norms));
  }
} // namespace mra

#endif // MRA_TASKS_RECONSTRUCT_H
