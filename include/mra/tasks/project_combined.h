#ifndef MRA_TASKS_PROJECT_COMBINED_H
#define MRA_TASKS_PROJECT_COMBINED_H

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <ttg.h>
#include "mra/kernels/project_2level.h"
#include "mra/misc/batch_size.h"
#include "mra/misc/device_wait.h"
#include "mra/misc/domain.h"
#include "mra/misc/functiondata.h"
#include "mra/misc/key.h"
#include "mra/misc/two_level.h"
#include "mra/misc/types.h"
#include "mra/functors/functionfunctor.h"
#include "mra/tensor/combinednode.h"
#include "mra/tensor/functionnode.h"
#include "mra/tensor/tensor.h"

namespace mra {

  /**
   * mra::make_project with tasks that handle two levels, for mra::make_compress_combined
   * (built with the same maps): the task at a key computes its functions at the key and, for
   * every function that continues there, at the key's children. The nodes at the children
   * stay in the task's packed output (a CombinedReconstructedNode with a slot per child,
   * keyed by the task's key, `packed`), the node at the key goes to `result`. A projection's
   * tree is deep and narrow near the special points; with half the tasks on every path and
   * about 8x fewer tasks, the per-task overhead of the device runtime matters less.
   *
   * Where the tasks are follows TwoLevelPlan, as for make_multiply_compressed_combined: a key
   * whose children map elsewhere gets a task for itself only (its children are the next
   * tasks); with ttg::Void maps the tasks are at even levels. A one-level task sends an empty
   * packed output where a function continues, which the compress task at its key takes.
   *
   * The functions are classified on the host for every node of the task as in make_project
   * (ended, negligible, refined regardless, or computed). The kernels compute the key first
   * and then the children, where the function continues at the key; a child of a key where it
   * turned out a leaf is Invalid. The leaf statuses come back with the batch (they decide
   * what is sent where), so the tasks are always batched: requires batching
   * (mra::batching_enabled()) and results through the batch slots
   * (detail::results_via_slot()).
   *
   * No forced refinement level (make_project's max_level). NDIM=3 as make_compress_combined.
   */
  template<typename T, mra::Dimension NDIM, typename FunctionSetT,
           typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_project_combined(
    const ttg::Buffer<mra::Domain<NDIM>>& db,
    const std::shared_ptr<FunctionSetT>& fns,
    std::size_t K,
    const mra::FunctionData<T, NDIM>& functiondata,
    const T thresh,
    const int truncate_mode,
    const T cell_min_width,
    ttg::Edge<mra::Key<NDIM>, void> control,
    ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> result,
    ttg::Edge<mra::Key<NDIM>, mra::CombinedReconstructedNode<T, NDIM>> packed_out,
    const char *name = "project_combined",
    ProcMap procmap = {},
    DeviceMap devicemap = {},
    std::shared_ptr<const mra::DenseTensor<T, 1>> data = {})
  {
#ifdef MRA_ENABLE_HOST
    static_assert(!sizeof(T), "make_project_combined: device backends only");
#else
    using key_type = mra::Key<NDIM>;
    using node_type = mra::FunctionsReconstructedNode<T, NDIM>;
    using combined_type = mra::CombinedReconstructedNode<T, NDIM>;
    using LeafInfo = mra::DenseTensor<LeafStatus, 1>;
    using function_type = typename FunctionSetT::function_type;
    using arg_type = detail::Project2Arg<function_type, T, NDIM>;
    using plan_type = TwoLevelPlan<NDIM, ProcMap, DeviceMap>;
    static constexpr size_type nc = key_type::num_children();

    if (!mra::batching_enabled() || !detail::results_via_slot()) {
      throw std::logic_error(std::string(name) + ": make_project_combined requires batching and results via the "
                             "batch slots");
    }

    ttg::Edge<key_type, LeafInfo> refine(std::string(name) + "-refine");

    /* the root: every function continues */
    auto dispatch_fn = [fns](const key_type& key) {
      LeafInfo leaf_info(fns->num_functions(key), ttg::scope::SyncIn);
      std::fill(leaf_info.buffer().host_ptr(), leaf_info.buffer().host_ptr() + leaf_info.size(), LeafStatus::Inner);
      ttg::send<0>(key, std::move(leaf_info));
    };
    auto dispatch_tt = ttg::make_tt<Space>(std::move(dispatch_fn), ttg::edges(control), ttg::edges(refine),
                                           std::string(name) + "-dispatch");

    const std::size_t max_batch_size = mra::get_batch_size();
    const size_type total_functions = fns->num_functions();
    auto batch_pool = detail::shared_pool_registry<arg_type>(max_batch_size);
    const plan_type plan = make_two_level_plan<NDIM>(procmap, devicemap);

    auto fn = [&db, K, thresh, truncate_mode, cell_min_width, gl = mra::GLbuffer<T>(), fns, data, batch_pool,
               total_functions, plan, &functiondata]
              (const key_type& key, const LeafInfo& leaf_info) -> TASKTYPE {
      const size_type N = fns->num_functions(key);
      const bool two = plan.root_role(key) == plan_type::Role::Two;
      auto fn_host_view = fns->host_view(key);
      const T* host_data = data ? data->buffer().host_ptr() : nullptr;
      const auto& domain_host = *db.host_ptr();
      const auto parent_info = leaf_info.current_view();

      /* the plan: per node (the key, then each child) and function, as make_project
       * classifies them; project2_compute for those the kernels decide */
      auto classify = [&](const key_type& k, T trunc) {
        const auto box = domain_host.template bounding_box<T>(k);
        return [&, k, trunc, box](size_type i) {
          if (mra::is_negligible<function_type, T, NDIM>(fn_host_view[i], box, trunc)) return LeafStatus::Invalid;
          if (k.level() < initial_level(fn_host_view[i])
              || mra::must_refine<function_type, T, NDIM>(fn_host_view[i], box, k.level(), host_data)) {
            return LeafStatus::Inner;
          }
          return project2_compute;
        };
      };
      const T trunc = mra::truncate_tol(key, thresh, cell_min_width, truncate_mode);
      const T child_trunc = mra::truncate_tol(key.child_at(0), thresh, cell_min_width, truncate_mode);
      std::vector<LeafStatus> status((1+nc)*N, LeafStatus::Invalid);
      std::vector<std::uint32_t> work;
      bool compute_at_key = false;
      std::array<bool, nc> compute_at_child{};
      {
        auto at_key = classify(key, trunc);
        for (size_type i = 0; i < N; ++i) {
          if (parent_info[i] == LeafStatus::Leaf || parent_info[i] == LeafStatus::Invalid) continue;
          status[i] = at_key(i);
          compute_at_key |= status[i] == project2_compute;
        }
        if (two) {
          for (size_type c = 0; c < nc; ++c) {
            auto at_child = classify(key.child_at(c), child_trunc);
            for (size_type i = 0; i < N; ++i) {
              if (status[i] == LeafStatus::Invalid) continue;
              status[(1+c)*N + i] = at_child(i);
              compute_at_child[c] |= status[(1+c)*N + i] == project2_compute;
            }
          }
        }
        for (size_type i = 0; i < N; ++i) {
          bool any = status[i] == project2_compute;
          for (size_type c = 0; c < nc && !any; ++c) any = status[(1+c)*N + i] == project2_compute;
          if (any) work.push_back(static_cast<std::uint32_t>(i));
        }
      }
      auto may_continue = [&](size_type i) { return status[i] == LeafStatus::Inner || status[i] == project2_compute; };
      bool any_may_continue = false;
      for (size_type i = 0; i < N; ++i) any_may_continue |= may_continue(i);

      /* the node at the key: storage for the functions computed there */
      node_type node(key, N);
      if (compute_at_key) {
        SparsityInfo sparsity(N, SparsityInfo::InitType::AllNonZero);
        for (size_type i = 0; i < N; ++i) if (status[i] != project2_compute) sparsity.remove(i);
        node.allocate(sparsity, K, ttg::scope::Allocate);
      }
      /* the children (two levels, where a function may continue): a slot each, with storage
       * for the functions computed there; the statuses are set once known */
      combined_type packed(key, K);
      if (two && any_may_continue) {
        for (size_type c = 0; c < nc; ++c) {
          SparsityInfo sparsity(N, SparsityInfo::InitType::AllNonZero);
          for (size_type i = 0; i < N; ++i) if (status[(1+c)*N + i] != project2_compute) sparsity.remove(i);
          packed.add_slot(key.child_at(c), sparsity, std::vector<LeafStatus>(N, LeafStatus::Invalid));
        }
        if (work.empty()) {
          /* no kernel writes it: the slots hold no coefficients, only their sparsity bytes,
           * which come from the host */
          packed.allocate(ttg::scope::SyncIn);
          T* host = packed.buffer().host_ptr();
          for (size_type c = 0; c < nc; ++c) {
            std::memcpy(host + packed.slot_offset(c), packed.slot_sparsity_data(c), packed.slot_count(c));
          }
        } else {
          packed.allocate();
        }
      }

      if (!work.empty()) {
        const auto& phibar = functiondata.get_phibar();
        const auto& hgT = functiondata.get_hgT();
        auto input = ttg::device::Input(db, gl, fns->buffer(), phibar.buffer(), hgT.buffer());
        if (compute_at_key) input.add(node.coeffs().buffer());
        if (!packed.empty()) input.add(packed.buffer());
        if (data) input.add(data->buffer());
        co_await ttg::device::select(input);

        /* views rebind on move-assignment only (a copy-assignment copies the values) */
        using coeffs_view_type = SparseTensorView<T, NDIM+1>;
        arg_type a;
        a.key = key;
        a.fns = DenseTensorView<function_type, 1>(fns->current_view(key));
        if (compute_at_key) a.coeffs = coeffs_view_type(node.coeffs().current_view());
        if (!packed.empty()) for (size_type c = 0; c < nc; ++c) a.child[c] = coeffs_view_type(packed.slot_view(c));
        a.trunc = trunc;
        a.child_trunc = child_trunc;
        a.has_coeffs = compute_at_key;
        a.two = !packed.empty();
        auto& domain = *db.current_device_ptr();
        const T* data_device = data ? data->current_view().data() : nullptr;
        auto batch = co_await ttg::device::coop<key_type>(a, node, packed, status, work);
        detail::submit_project2_batch_leader<function_type, T, NDIM>(batch, *batch_pool, domain,
                                                                     gl.current_device_ptr(), phibar.current_view(),
                                                                     hgT.current_view(), K, thresh, data_device,
                                                                     total_functions);
        /* status holds the resolved plan once the batch's stream work completed; the rest of
         * the task (bookkeeping and sends) runs on a worker */
        MRA_WAIT_FINAL();
      }

      /* a function that ends at the key ends at its children */
      for (size_type i = 0; i < N; ++i) {
        if (status[i] == LeafStatus::Inner) continue;
        for (size_type c = 0; c < nc; ++c) status[(1+c)*N + i] = LeafStatus::Invalid;
      }

      /* the node at the key: coefficients for the leafs only, none at all without a leaf */
      bool any_inner = false, any_leaf = false;
      for (size_type i = 0; i < N; ++i) {
        node.set_leaf(i, status[i]);
        any_inner |= status[i] == LeafStatus::Inner;
        any_leaf |= status[i] == LeafStatus::Leaf;
        if (compute_at_key && status[i] != LeafStatus::Leaf) node.set_zero(i); // as project2_finish_kernel
      }
      if (!any_leaf && compute_at_key) {
        node = node_type(key, N);
        for (size_type i = 0; i < N; ++i) node.set_leaf(i, status[i]);
      }

      auto outputs = ttg::device::forward();
      if (two) {
        for (size_type c = 0; c < nc; ++c) {
          bool child_inner = false;
          for (size_type i = 0; i < N; ++i) {
            const LeafStatus st = status[(1+c)*N + i];
            if (!packed.empty()) {
              packed.set_slot_status(c, i, st);
              if (st != LeafStatus::Leaf) packed.set_slot_zero(c, i); // as project2_finish_kernel on the device
            }
            child_inner |= st == LeafStatus::Inner;
          }
          if (!child_inner) continue;
          /* the grandchildren below this child are the keys of the next tasks */
          LeafInfo child_info(N, ttg::scope::SyncIn);
          std::copy(&status[(1+c)*N], &status[(2+c)*N], child_info.buffer().host_ptr());
          std::vector<key_type> keys;
          const key_type child = key.child_at(c);
          for (size_type g = 0; g < nc; ++g) keys.push_back(child.child_at(g));
          outputs.push_back(ttg::device::broadcast<0>(std::move(keys), std::move(child_info)));
        }
      } else if (any_inner) {
        LeafInfo key_info(N, ttg::scope::SyncIn);
        std::copy(&status[0], &status[N], key_info.buffer().host_ptr());
        std::vector<key_type> keys;
        for (size_type c = 0; c < nc; ++c) keys.push_back(key.child_at(c));
        outputs.push_back(ttg::device::broadcast<0>(std::move(keys), std::move(key_info)));
      }
      outputs.push_back(ttg::device::send<1>(key, std::move(node)));
      /* the packed output goes to the compress task at the key, which exists where a
       * function continues (also empty with one level) */
      if (any_inner) outputs.push_back(ttg::device::send<2>(key, std::move(packed)));
      co_await std::move(outputs);
    };

    auto tt = ttg::make_tt<Space>(std::move(fn), ttg::edges(refine), ttg::edges(refine, result, packed_out), name);
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
      tt->set_keymap(procmap);
      dispatch_tt->set_keymap(procmap);
    }
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) {
      tt->set_devicemap(devicemap);
    }
    tt->set_batch_matcher([](const key_type&, const key_type&) { return true; }, max_batch_size);

    auto ins = std::make_tuple(dispatch_tt->template in<0>());
    auto outs = std::make_tuple(tt->template out<1>(), tt->template out<2>());
    std::vector<std::unique_ptr<ttg::TTBase>> ops(2);
    ops[0] = std::move(dispatch_tt);
    ops[1] = std::move(tt);
    return make_ttg(std::move(ops), ins, outs, name);
#endif // MRA_ENABLE_HOST
  }

} // namespace mra

#endif // MRA_TASKS_PROJECT_COMBINED_H
