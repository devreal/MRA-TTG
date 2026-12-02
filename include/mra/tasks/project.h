#ifndef MRA_TASKS_PROJECT_H
#define MRA_TASKS_PROJECT_H

#include <ttg.h>
#include "mra/kernels.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/domain.h"
#include "mra/misc/options.h"
#include "mra/misc/functiondata.h"
#include "mra/misc/functionset.h"
#include "mra/ops/functions.h"
#include "mra/tensor/sparsitymanager.h"
#include "mra/tensor/tensor.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/functionnode.h"
#include "mra/tensor/functionnorm.h"
#include "mra/functors/gaussian.h"
#include "mra/functors/functionfunctor.h"
#include "mra/misc/batch_size.h"
#include "mra/misc/device_wait.h"

#include <ttg/serialization/backends.h>
#include <ttg/serialization/std/array.h>

namespace mra{
  template<typename T, mra::Dimension NDIM, typename FunctionSetT,
           typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_project(
    const ttg::Buffer<mra::Domain<NDIM>>& db,
    const std::shared_ptr<FunctionSetT>& fns,
    std::size_t K,
    int max_level,
    const mra::FunctionData<T, NDIM>& functiondata,
    const T thresh, /// should be scalar value not complex
    const int truncate_mode,
    const T cell_min_width,
    ttg::Edge<mra::Key<NDIM>, void> control,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> result,
    const char *name = "project",
    ProcMap procmap = {},
    DeviceMap devicemap = {},
    /// data the functors use next to their own members, shared by the set (e.g., the atoms of
    /// a molecule, see mra::MolecularPotential): selected read-only with the functors, passed
    /// to their evaluation on the device and to must_refine on the host
    std::shared_ptr<const mra::DenseTensor<T, 1>> data = {})
  {
    /**
     * We need to track which functions have reached their leaf level at each position in the tree.
     */
    using LeafInfo = typename mra::DenseTensor<LeafStatus, 1>;
    ttg::Edge<mra::Key<NDIM>, LeafInfo> refine("refine");

    /**
     * Takes the control input and sends an empty LeafInfo to the root of project.
     */
    auto dispatch_fn = [fns](const Key<NDIM>& key) {
      LeafInfo leaf_info(fns->num_functions(key), ttg::scope::SyncIn);
      auto host_ptr = leaf_info.buffer().host_ptr();
      assert(host_ptr != nullptr);
      std::fill(host_ptr, host_ptr + leaf_info.size(), LeafStatus::Inner);
      ttg::send<0>(key, std::move(leaf_info));
    };
    auto dispatch_tt = ttg::make_tt<Space>(std::move(dispatch_fn), ttg::edges(control), edges(refine), std::string(name) + "-dispatch");

    /* batching is controlled process-wide (mra/misc/batch_size.h), read once here; the
     * functors' data, the domain and the quadrature data are the same for every node, so any
     * two tasks may be batched (a node with a single function, e.g. a potential, would
     * otherwise launch one thread block per kernel) */
    using function_type = typename FunctionSetT::function_type;
    const std::size_t max_batch_size = mra::get_batch_size();
    const bool enable_batching = mra::batching_enabled();
    const size_type total_functions = fns->num_functions();
#ifndef MRA_ENABLE_HOST
    std::shared_ptr<detail::GroupedBatchPoolRegistry<detail::FcoeffsBatchArg<function_type, T, NDIM>>> batch_pool;
    if (enable_batching) {
      batch_pool = detail::shared_pool_registry<detail::FcoeffsBatchArg<function_type, T, NDIM>>(max_batch_size);
    }
#else  // MRA_ENABLE_HOST
    std::nullptr_t batch_pool = nullptr; // never used, only captured
#endif // MRA_ENABLE_HOST

    /* create a non-owning buffer for domain and capture it */
    auto fn = [&, K, max_level, thresh, truncate_mode, cell_min_width, gl = mra::GLbuffer<T>(), fns, name, data,
               enable_batching, batch_pool, total_functions]
              (const mra::Key<NDIM>& key, const LeafInfo& leaf_info) -> TASKTYPE {
      using key_type = typename mra::Key<NDIM>;
      using node_type = typename mra::FunctionsReconstructedNode<T, NDIM>;

      size_type N = fns->num_functions(key);
      SparsityInfo sparsity(N, SparsityInfo::InitType::AllNonZero); // start with all non-zero, we'll remove the zero ones as we go
      node_type result(key, N); // empty for fast-paths, no need to zero out

#ifndef MRA_ENABLE_HOST
      auto outputs = ttg::device::forward();
#endif // MRA_ENABLE_HOST
      auto fn_host_view = fns->host_view(key); // force the host view to be used
      const auto box = db.host_ptr()->template bounding_box<T>(key);
      const auto trunc = mra::truncate_tol(key,thresh,cell_min_width,truncate_mode);
      auto parent_info = leaf_info.current_view();
      const T* host_data = data ? data->buffer().host_ptr() : nullptr;

      /**
       * Classify each function at this node (on the host):
       *  - its parent was a leaf (or below one): Invalid here and below;
       *  - negligible in the box: zero here and below (Invalid);
       *  - above its initial level, or a box it must refine (e.g. near a special point, see
       *    mra::must_refine): an inner node without coefficients, refined further;
       *  - otherwise: its coefficients are computed by the kernel, which decides whether it is
       *    a leaf.
       * result_leaf_info is what the children receive: Inner for the functions they continue,
       * Leaf or Invalid for those that end here. The kernel writes it for the functions it
       * computes; the others are filled in here (SyncIn: the fill reaches the device copy).
       */
      LeafInfo result_leaf_info(N, ttg::scope::SyncIn);
      LeafStatus* child_info = result_leaf_info.buffer().host_ptr();
      bool any_compute = false;
      bool any_refine = false;
      for (std::size_t i = 0; i < N; ++i) {
        if (parent_info[i] == LeafStatus::Leaf || parent_info[i] == LeafStatus::Invalid) {
          result.set_leaf(i, LeafStatus::Invalid);
          child_info[i] = LeafStatus::Invalid;
          sparsity.remove(i);
        } else if (mra::is_negligible<function_type,T,NDIM>(fn_host_view[i], box, trunc)) {
          // zero here: Invalid, as the kernel marks it (a Leaf must carry coefficients)
          result.set_leaf(i, LeafStatus::Invalid);
          child_info[i] = LeafStatus::Invalid;
          sparsity.remove(i);
        } else if (key.level() < initial_level(fn_host_view[i])
                   || mra::must_refine<function_type,T,NDIM>(fn_host_view[i], box, key.level(), host_data)) {
          result.set_leaf(i, LeafStatus::Inner);
          child_info[i] = LeafStatus::Inner;
          sparsity.remove(i);
          any_refine = true;
        } else {
          // overwritten by the kernel
          child_info[i] = LeafStatus::Invalid;
          any_compute = true;
        }
      }

      if (any_compute) {
        /**
         * BEGIN FCOEFFS HERE
         * TODO: figure out a way to outline this into a function or coroutine
         */
        // allocate tensor
        result.allocate(sparsity, K, ttg::scope::Allocate);
        auto& coeffs = result.coeffs();

        // Only the functions computed here are still non-zero in sparsity, and only they get a
        // thread-block launched below, so tmp only needs scratch space for those.
        const size_type n_nonzero = sparsity.count_nonzero();

        // compute the norm of functions
        auto result_norms = FunctionNorms(name, result);

        /* global function data */
        const auto& phibar = functiondata.get_phibar();
        const auto& hgT = functiondata.get_hgT();

        /* temporaries */
        const std::size_t tmp_size = fcoeffs_tmp_size<NDIM>(K)*n_nonzero;
        ttg::Buffer<T, DeviceAllocator<T>> tmp_scratch(tmp_size, ttg::scope::Allocate);

        /* TODO: cannot do this from a function, had to move it into the main task */
#ifndef MRA_ENABLE_HOST
        if (data) {
          co_await ttg::device::select(db, gl, fns->buffer(), coeffs.buffer(), phibar.buffer(),
                                      hgT.buffer(), tmp_scratch, result_norms.buffer(),
                                      leaf_info.buffer(), result_leaf_info.buffer(), data->buffer());
        } else {
          co_await ttg::device::select(db, gl, fns->buffer(), coeffs.buffer(), phibar.buffer(),
                                      hgT.buffer(), tmp_scratch, result_norms.buffer(),
                                      leaf_info.buffer(), result_leaf_info.buffer());
        }
#endif
        auto coeffs_view      = coeffs.current_view();
        auto phibar_view      = phibar.current_view();
        auto hgT_view         = hgT.current_view();
        T* tmp_device         = tmp_scratch.current_device_ptr();
        auto  fn_view         = fns->current_view(key); // the view for the functions in this batch
        auto& domain          = *db.current_device_ptr();
        auto  gldata          = gl.current_device_ptr();
        auto leaf_info_view    = leaf_info.current_view();
        auto result_leaf_info_view = result_leaf_info.current_view();
        const T* data_device = data ? data->current_view().data() : nullptr;

#ifndef MRA_ENABLE_HOST
        if (enable_batching) {
          /* the coefficients' sparsity is pushed by the leader along with the batch; coop()
           * takes references to the members' arguments, which their frames keep alive */
          T trunc_tol = trunc;
          auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(key, fn_view, coeffs_view, leaf_info_view,
                                                                  result_leaf_info_view, tmp_device, trunc_tol,
                                                                  coeffs, n_nonzero);
          detail::submit_fcoeffs_batch_leader<function_type, T, NDIM>(batch, *batch_pool, domain, gldata,
                                                                      phibar_view, hgT_view, K, thresh,
                                                                      data_device, total_functions);
        } else
#endif // MRA_ENABLE_HOST
        {
          SparsityManager sparseman(coeffs);
          sparseman.populate_device_sparsity();

          /* submit the kernel */
          submit_fcoeffs_kernel(domain, gldata, fn_view, key, K, tmp_device,
                                phibar_view, hgT_view, coeffs_view,
                                thresh, trunc,
                                leaf_info_view, result_leaf_info_view, n_nonzero, data_device,
                                ttg::device::current_stream());
        }

        result_norms.compute();

        /* wait and get is_leaf back */
#ifndef MRA_ENABLE_HOST
        MRA_WAIT_FINAL(result_leaf_info.buffer(), result_norms.buffer());
#endif

        result_norms.verify(); // extracts the norms and stores them in the node
        const LeafStatus* is_leafs_arr = result_leaf_info.buffer().host_ptr();
        for (std::size_t i = 0; i < N; ++i) {
          if (sparsity.is_zero(i)) continue; // classified on the host above
          result.set_leaf(i, is_leafs_arr[i]);
          any_refine |= (is_leafs_arr[i] == LeafStatus::Inner);
          // only leafs keep coefficients: fcoeffs_sparsity_kernel zeroed the others in the
          // device copy of the sparsity, the host copy (which travels with the node) follows
          if (is_leafs_arr[i] != LeafStatus::Leaf) result.set_zero(i);
        }
        /**
         * END FCOEFFS HERE
         */
      }

      //std::cout << name << " " << key << " result " << result << ", sparsity " << sparsity << std::endl;

      /**
       * Handle forced level if provided by user.
       */
      if (max_level > 0) {
        if (key.level() == max_level) {
          result.set_all_leaf(LeafStatus::Leaf);
          any_refine = false;
        }
        else {
          result.set_all_leaf(LeafStatus::Inner);
          std::fill(child_info, child_info + N, LeafStatus::Inner);
          any_refine = true;
        }
      }

      if (any_refine) {
        if (!result.is_any_leaf()) {
          result = node_type(key, N); // drop coeffs if none of the functions are leafs
          result.set_all_leaf(LeafStatus::Inner);
          for (std::size_t i = 0; i < N; ++i) {
            if (child_info[i] != LeafStatus::Inner) result.set_leaf(i, LeafStatus::Invalid);
          }
        }
        std::vector<mra::Key<NDIM>> bcast_keys;
        for (auto child : children(key)) bcast_keys.push_back(child);
#ifndef MRA_ENABLE_HOST
        outputs.push_back(ttg::device::broadcast<0>(std::move(bcast_keys), std::move(result_leaf_info)));
#else
        ttg::broadcast<0>(bcast_keys, std::move(result_leaf_info));
#endif
      }
#ifndef MRA_ENABLE_HOST
      outputs.push_back(ttg::device::send<1>(key, std::move(result))); // always produce a result
      co_await std::move(outputs);
#else
      ttg::send<1>(key, std::move(result));
#endif
    };

    auto tt = ttg::make_tt<Space>(std::move(fn), ttg::edges(refine),
                                  ttg::edges(refine,result), name);
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
      tt->set_keymap(procmap);
      dispatch_tt->set_keymap(procmap);
    }
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) {
      tt->set_devicemap(devicemap);
    }
#ifndef MRA_ENABLE_HOST
    if (enable_batching) {
      tt->set_batch_matcher([](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; }, max_batch_size);
    }
#endif // MRA_ENABLE_HOST

    auto ins = std::make_tuple(dispatch_tt->template in<0>());
    auto outs = std::make_tuple(tt->template out<1>());
    std::vector<std::unique_ptr<ttg::TTBase>> ops(2);
    ops[0] = std::move(dispatch_tt);
    ops[1] = std::move(tt);

    return make_ttg(std::move(ops), ins, outs, name);
  }
} // namespace mra

#endif // MRA_TASKS_PROJECT_H
