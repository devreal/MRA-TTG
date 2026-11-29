#ifndef MRA_TASKS_GAXPY_H
#define MRA_TASKS_GAXPY_H

#include <any>
#include <ttg.h>
#include "mra/misc/device_wait.h"
#include "mra/kernels.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/batch_size.h"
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
  /**
   * scalarA * in1 + scalarB * in2, node by node. A node is forwarded unchanged where one input
   * is empty (with all children leafs) and the other's scalar is 1, or where a scalar is 0.
   * With forward == false every result node is a new node instead: then an input node is never
   * passed on, as a graph must not do with nodes a FunctionVector feeds with `keep` if they could
   * reach a consumer that takes them over (a store, make_truncate).
   */
  template<typename T, mra::Dimension NDIM, typename FunctionSetT,
           typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_gaxpy(const T scalarA, const T scalarB,
                  const std::shared_ptr<FunctionSetT>& fns,
                  const size_t K,
                  ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in1,
                  ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in2,
                  ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> out,
                  const char* name = "gaxpy",
                  ProcMap procmap = {},
                  DeviceMap devicemap = {},
                  bool forward = true)
  {
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> S1, S2; // to balance trees

    /* batching is controlled process-wide (mra/misc/batch_size.h), read once here; the
     * scalars are the same for every node, so any two tasks may be batched */
    const std::size_t max_batch_size = mra::get_batch_size();
    const bool enable_batching = mra::batching_enabled();
    const size_type total_functions = fns->num_functions();
#ifndef MRA_ENABLE_HOST
    std::shared_ptr<detail::GroupedBatchPoolRegistry<detail::GaxpyBatchArg<T, NDIM>>> batch_pool;
    if (enable_batching) {
      batch_pool = detail::shared_pool_registry<detail::GaxpyBatchArg<T, NDIM>>(max_batch_size);
    }
#else  // MRA_ENABLE_HOST
    std::nullptr_t batch_pool = nullptr; // never used, only captured
#endif // MRA_ENABLE_HOST

    auto func = [fns, K, scalarA, scalarB, name, enable_batching, batch_pool, total_functions, forward](
              const mra::Key<NDIM>& key,
              const mra::FunctionsCompressedNode<T, NDIM>& t1,
              const mra::FunctionsCompressedNode<T, NDIM>& t2) -> TASKTYPE {

#ifndef MRA_ENABLE_HOST
      auto sends = ttg::device::forward();
      auto send_out = [&]<typename S>(S&& out){
        sends.push_back(ttg::device::send<0>(key, std::forward<S>(out)));
      };
#else
      auto send_out = [&]<typename S>(S&& out){
        ttg::send<0>(key, std::forward<S>(out));
      };
#endif

      size_type N = fns->num_functions(key);

      //std::cout << name << " " << key << " t1 empty " << t1.empty() << " t2 empty " << t2.empty() << std::endl;

      /**
       * We can forward inputs only if the scalars are right and if the other input is empty and
       * all its children are leafs. Otherwise we need to compute the GAXPY and/or adjust the leaf information.
       */
      if ((t1.empty() && t2.empty())) {
        /* send out an empty result */
        auto out = mra::FunctionsCompressedNode<T, NDIM>(key, N); // out -> result
        mra::apply_leaf_info(out, t1, t2);
        //std::cout << name << " " << key << " t1 empty, t2 empty, all leafs " << out.is_all_child_leaf() << std::endl;
        send_out(std::move(out));
      } else if (forward && (scalarA == 0.0 || (t1.empty() && scalarB == 1.0)) && t1.is_all_child_leaf()) {
        // just send t2, t1 is empty and all children are leafs
        send_out(t2);
      } else if (forward && (scalarB == 0.0 || (t2.empty() && scalarA == 1.0)) && t2.is_all_child_leaf()) {
        // just send t1, t2 is empty and all children are leafs
        send_out(t1);
      } else {


        SparsityInfo sparsity(N, SparsityInfo::InitType::AllZero);
        sparsity.nonzero_if_any(t1, t2);
        // out's own sparsity (built below) is exactly this OR, so a single
        // on-device scan of out's sparsity (find_nth_nonzero) suffices to
        // recover each real function id -- no union scan needed here.
        const size_type n_nonzero = sparsity.count_nonzero();

        auto out = mra::FunctionsCompressedNode<T, NDIM>(key, sparsity, K, ttg::scope::Allocate);

        /* adapt the leaf information of the result: if the children of both nodes are leafs then
         * the children of the output node are leafs as well. */
        mra::apply_leaf_info(out, t1, t2);
        //std::cout << name << " " << key << " all leafs " << out.is_all_child_leaf() << std::endl;

        auto norms = FunctionNorms(name, out, t1, t2);

#ifndef MRA_ENABLE_HOST
        auto input = ttg::device::Input(out.coeffs().buffer());
        if (!t1.empty()) {
          input.add(t1.coeffs().buffer());
        }
        if (!t2.empty()) {
          input.add(t2.coeffs().buffer());
        }
        input.add(norms.buffer());
        co_await ttg::device::select(input);
#endif
        auto t1_view = t1.coeffs().current_view();
        auto t2_view = t2.coeffs().current_view();
        auto out_view = out.coeffs().current_view();

#ifndef MRA_ENABLE_HOST
        if (enable_batching) {
          /* the output's sparsity is pushed by the leader along with the batch */
          auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(t1_view, t2_view, out_view, N,
                                                                  out.coeffs(), n_nonzero);
          detail::submit_gaxpy_batch_leader<T, NDIM>(batch, *batch_pool, scalarA, scalarB, K, total_functions);
        } else
#endif // MRA_ENABLE_HOST
        {
          auto sparseman = make_sparsity_manager(out);
          sparseman.populate_device_sparsity();

          submit_gaxpy_kernel(key, t1_view, t2_view, out_view,
                              scalarA, scalarB, N, n_nonzero, K, ttg::device::current_stream());
        }

        /* Nothing comes back to the host (unless MRA_CHECK_NORMS), but waiting has the members
         * of a batch prepare their sends once the batch completed, instead of between the
         * leader's launch and the stream event recorded after the batch was submitted. */
        norms.compute();
#ifndef MRA_ENABLE_HOST
        MRA_WAIT_FINAL(norms.buffer());
#endif // MRA_ENABLE_HOST
        norms.verify();

        send_out(std::move(out));
      }

      std::vector<mra::Key<NDIM>> child_keys_left, child_keys_right;
      /**
       * Check for each child whether all functions are leafs in t1 and t2.
       * For any child where all functions are leafs in only one side, we need to broadcast an empty node.
       */
      for (auto child : children(key)) {
        const auto childidx = child.childindex();
        bool t1_all_child_leaf = t1.is_all_child_leaf(child);
        bool t2_all_child_leaf = t2.is_all_child_leaf(child);
        if (t1_all_child_leaf && !t2_all_child_leaf) {
          //std::cout << name << " " << key << " balancing tree to left " << child << std::endl;
          child_keys_left.push_back(child);
        }
        if (!t1_all_child_leaf && t2_all_child_leaf) {
          //std::cout << name << " " << key << " balancing tree to right " << child << std::endl;
          child_keys_right.push_back(child);
        }
      }
      if (child_keys_left.size() > 0) {
#ifndef MRA_ENABLE_HOST
        sends.push_back(ttg::device::broadcast<1>(
                          std::move(child_keys_left),
                          mra::FunctionsCompressedNode<T, NDIM>(key, N)));
#else
        ttg::broadcast<1>(std::move(child_keys_left),
                          mra::FunctionsCompressedNode<T, NDIM>(key, N));
#endif // MRA_ENABLE_HOST
      }
      if (child_keys_right.size() > 0) {
#ifndef MRA_ENABLE_HOST
        sends.push_back(ttg::device::broadcast<2>(
                          std::move(child_keys_right),
                          mra::FunctionsCompressedNode<T, NDIM>(key, N)));
#else
        ttg::broadcast<2>(std::move(child_keys_right),
                          mra::FunctionsCompressedNode<T, NDIM>(key, N));
#endif // MRA_ENABLE_HOST
      }

#ifndef MRA_ENABLE_HOST
       co_await std::move(sends);
#endif // MRA_ENABLE_HOST
    };

    auto tt = ttg::make_tt<Space>(std::move(func),
                                  ttg::edges(ttg::fuse(S1, in1), ttg::fuse(S2, in2)),
                                  ttg::edges(out, S1, S2), name,
                                  {"in1", "in2"},
                                  {"out", "S1", "S2"});

    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) tt->set_devicemap(devicemap);
#ifndef MRA_ENABLE_HOST
    if (enable_batching) {
      tt->set_batch_matcher([](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; }, max_batch_size);
    }
#endif // MRA_ENABLE_HOST
    return tt;
}

  template<typename T, mra::Dimension NDIM>
  auto make_gaxpy(ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> in1,
                ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> out,
                const T scalarA,
                const size_t N,
                const size_t K,
                const char* name = "gaxpy_ovld")
  {
    auto func = [N](const mra::Key<NDIM>& key){
      return FunctionsCompressedNode<T, NDIM>(key, N);
    };

    auto rank = ttg::default_execution_context().rank();

    auto pmap = [rank](const mra::Key<NDIM>& key){
      return rank;
    };

    ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> dummy{"gaxpy_dummy", true,
                                                                            {std::any{}, std::move(func), std::move(pmap)}};


    return make_gaxpy(in1, dummy, out, scalarA, 0.0, N, K, name);
  }
} // namespace mra

#endif // MRA_TASKS_GAXPY_H
