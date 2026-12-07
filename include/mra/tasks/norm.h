#ifndef MRA_TASKS_NORM_H
#define MRA_TASKS_NORM_H

#include <cassert>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <ttg.h>
#include "mra/misc/device_wait.h"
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
#include <ttg/serialization/std/vector.h>

namespace mra{
  namespace detail {
    /**
     * The compute task of make_norm and make_norm_tree: the squared norms of the functions
     * at each node of `input`, sent to the reduction at the same key on `norm_e`, with an
     * empty vector for every child that does not exist (all functions have a leaf there).
     * With send_present, also sends on `present_e`, to every child that exists, which functions
     * continue there, for all children (std::vector<char> of num_children x N, child-major; a
     * child reads its row, see norm_tree_present), and the same, all set, to the root itself.
     */
    template <typename T, Dimension NDIM, typename FunctionSetT, typename BatchPool>
    auto make_norm_compute(const std::shared_ptr<FunctionSetT>& fns,
                           size_type K,
                           ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> input,
                           ttg::Edge<mra::Key<NDIM>, std::vector<T>> norm_e,
                           const std::string& name,
                           bool enable_batching,
                           BatchPool batch_pool,
                           ttg::Edge<mra::Key<NDIM>, std::vector<char>> present_e,
                           bool send_present) {
      using norm_tensor_type = mra::DenseTensor<T, 1>;
      using norm_vector_type = std::vector<T>;
      /**
       * Computes the squared norms of the functions at this node and sends them to the
       * reduction at the same key. For every child that does not exist (all functions
       * have a leaf there), an empty vector is sent in its place.
       */
      auto compute_fn = [fns, K, name, enable_batching, batch_pool, send_present](
                          const mra::Key<NDIM>& key,
                          const mra::FunctionsCompressedNode<T, NDIM>& in) -> TASKTYPE {
        const size_type N = fns->num_functions(key);
        const size_type n_nonzero = in.empty() ? 0 : in.coeffs().sparsity().count_nonzero();

        norm_vector_type norms;
#ifndef MRA_ENABLE_HOST
        /* with results_via_slot(), the batch's kernel writes the norms into its slot, from where
         * they are copied straight into `norms` before this task resumes (see submit_norm_batch_leader) */
        if (n_nonzero > 0 && enable_batching && detail::results_via_slot()) {
          norms.resize(N);
          auto fnnorms = FunctionNorms(name.c_str(), in);
          co_await ttg::device::select(in.coeffs().buffer(), fnnorms.buffer());
          auto node_view = in.coeffs().current_view();
          T* norm_result_ptr = norms.data();
          auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(node_view, norm_result_ptr, N, n_nonzero);
          detail::submit_norm_batch_leader<T, NDIM>(batch, *batch_pool, K, name.c_str());
          fnnorms.compute();
#if defined(MRA_CHECK_NORMS)
          MRA_WAIT_FINAL(fnnorms.buffer());
#else
          MRA_WAIT_FINAL();
#endif
          fnnorms.verify();
        } else
#endif // MRA_ENABLE_HOST
        if (n_nonzero > 0) {
          /* the kernel writes every function's entry, no need to sync the tensor in */
          auto norms_result = norm_tensor_type(N, ttg::scope::SyncOut);
          auto fnnorms = FunctionNorms(name.c_str(), in);
#ifndef MRA_ENABLE_HOST
          co_await ttg::device::select(norms_result.buffer(), in.coeffs().buffer(), fnnorms.buffer());
#endif // MRA_ENABLE_HOST
          auto node_view = in.coeffs().current_view();
          auto norm_result_view = norms_result.current_view();
#ifndef MRA_ENABLE_HOST
          if (enable_batching) {
            T* norm_result_ptr = norm_result_view.data();
            auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(node_view, norm_result_ptr, N, n_nonzero);
            detail::submit_norm_batch_leader<T, NDIM>(batch, *batch_pool, K, name.c_str());
          } else
#endif // MRA_ENABLE_HOST
          {
            submit_norm_kernel<T, NDIM>(key, N, K, node_view, norm_result_view, ttg::device::current_stream());
          }

          fnnorms.compute();
#ifndef MRA_ENABLE_HOST
          MRA_WAIT_FINAL(norms_result.buffer(), fnnorms.buffer());
#endif // MRA_ENABLE_HOST
          fnnorms.verify();

          /* the tensor only carries the norms out of the kernel */
          const T* host_norms = norms_result.buffer().host_ptr();
          norms.assign(host_norms, host_norms + N);
        }

        std::vector<mra::Key<NDIM>> missing; // keys at which to stand in for a missing child
        std::vector<mra::Key<NDIM>> existing; // the children that exist
        for (auto child : children(key)) {
          if (in.is_all_child_leaf(child)) missing.push_back(key);
          else existing.push_back(child);
        }
        constexpr size_type num_children = mra::Key<NDIM>::num_children();
        std::vector<char> present;
        if (send_present && !existing.empty()) {
          present.resize(num_children*N);
          for (size_type c = 0; c < num_children; ++c) {
            for (size_type j = 0; j < N; ++j) present[c*N + j] = !in.is_child_leaf(int(j), int(c));
          }
        }
#ifndef MRA_ENABLE_HOST
        auto sends = ttg::device::forward(ttg::device::send<0>(key, std::move(norms)));
        if (!missing.empty()) sends.push_back(ttg::device::broadcast<0>(std::move(missing), norm_vector_type{}));
        if (send_present && !existing.empty()) {
          sends.push_back(ttg::device::broadcast<1>(std::move(existing), std::move(present)));
        }
        if (send_present && key.level() == 0) {
          sends.push_back(ttg::device::send<1>(key, std::vector<char>(num_children*N, 1)));
        }
        co_await std::move(sends);
#else  // MRA_ENABLE_HOST
        ttg::send<0>(key, std::move(norms));
        for (auto& k : missing) ttg::send<0>(k, norm_vector_type{});
        if (send_present) {
          for (auto& k : existing) ttg::send<1>(k, present);
          if (key.level() == 0) ttg::send<1>(key, std::vector<char>(num_children*N, 1));
        }
#endif // MRA_ENABLE_HOST
      };

      return ttg::make_tt<Space>(std::move(compute_fn), ttg::edges(input), ttg::edges(norm_e, present_e),
                                 name + "-compute", {"input"}, {"norms", "present"});
    }

    /** a task consuming an edge nothing is sent on: TTG requires every output terminal connected */
    template <typename KeyT, typename ValueT>
    std::unique_ptr<ttg::TTBase> make_unused_sink(ttg::Edge<KeyT, ValueT> e, const std::string& name) {
      return ttg::make_tt([](const KeyT&, const ValueT&) {}, ttg::edges(e), ttg::edges(), name, {"unused"}, {});
    }

    /** sums the squared norms arriving at a reduction (empty: zero) */
    template <typename T>
    void add_normsq(std::vector<T>& a, const std::vector<T>& b) {
      if (b.empty()) return;
      if (a.empty()) {
        a = b;
        return;
      }
      assert(a.size() == b.size());
      for (std::size_t j = 0; j < a.size(); ++j) a[j] += b[j];
    }
  } // namespace detail

  /**
   * The reduction of make_norm: at every node of a tree, the squared norms of its functions
   * arrive on `normsq` (std::vector<T>, empty for zero), together with one vector per child
   * (the child's sum, or an empty one in place of a child without a node). They are summed
   * and sent up to the parent; at the root, the norms (square roots) are sent on `result`.
   * Host tasks only. For producers other than make_norm's compute task, e.g.
   * make_gaxpy_indexed's normsq_out.
   */
  template <typename T, Dimension NDIM, typename FunctionSetT, typename ProcMap = ttg::Void>
  auto make_norm_reduce(const std::shared_ptr<FunctionSetT>& fns,
                        ttg::Edge<mra::Key<NDIM>, std::vector<T>> normsq,
                        ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> result,
                        const std::string& name,
                        ProcMap procmap = {}) {
    using norm_vector_type = std::vector<T>;
    static constexpr const int num_children = mra::Key<NDIM>::num_children();
    auto reduce_fn = [fns](const mra::Key<NDIM>& key, norm_vector_type&& sum) {
      if (key.level() == 0) {
        const size_type N = fns->num_functions(key);
        auto norms = mra::DenseTensor<T, 1>(N);
        T* ptr = norms.buffer().host_ptr();
        for (size_type j = 0; j < N; ++j) {
          ptr[j] = sum.empty() ? T(0) : std::sqrt(sum[j]);
        }
        ttg::send<1>(key, std::move(norms));
      } else {
        ttg::send<0>(key.parent(), std::move(sum));
      }
    };
    auto reduce_tt = ttg::make_tt(std::move(reduce_fn), ttg::edges(normsq), ttg::edges(normsq, result),
                                  name + "-reduce", {"norms"}, {"parent", "result"});
    reduce_tt->template set_input_reducer<0>([](norm_vector_type& a, const norm_vector_type& b) {
      detail::add_normsq(a, b);
    }, 1 + num_children);
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) reduce_tt->set_keymap(procmap);
    return reduce_tt;
  }

  /**
   * Compute the norms of a set of functions in compressed form. The squared norms
   * of every node are computed independently (and in parallel) by the compute task
   * and summed up the tree by a separate, host-side reduction task, which takes the
   * square root at the root and sends the result out.
   *
   * Partial norms travel as std::vector<T> rather than a norm tensor, so that only
   * the compute task holds (pinned) tensor memory, and only for the kernel's output.
   * An empty vector stands for all-zero norms.
   */
  template <typename T, Dimension NDIM, typename FunctionSetT,
            typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_norm(const std::shared_ptr<FunctionSetT>& fns,
                 size_type K,
                 ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> input,
                 ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> result,
                 const char* name = "norm",
                 ProcMap procmap = {},
                 DeviceMap devicemap = {}) {
    using norm_vector_type = std::vector<T>;
    /* squared norms into the reduction at a key: one from the node itself, one per child */
    ttg::Edge<mra::Key<NDIM>, norm_vector_type> norm_e(std::string(name) + "-norms");

    /* batching is controlled process-wide (mra/misc/batch_size.h), read once here;
     * there is no operator data, so any two tasks may be batched */
    const std::size_t max_batch_size = mra::get_batch_size();
    const bool enable_batching = mra::batching_enabled();
#ifndef MRA_ENABLE_HOST
    std::shared_ptr<detail::GroupedBatchPoolRegistry<detail::NormBatchArg<T, NDIM>>> batch_pool;
    if (enable_batching) {
      batch_pool = detail::shared_pool_registry<detail::NormBatchArg<T, NDIM>>(max_batch_size);
    }
#else  // MRA_ENABLE_HOST
    std::nullptr_t batch_pool = nullptr; // never used, only captured
#endif // MRA_ENABLE_HOST

    ttg::Edge<mra::Key<NDIM>, std::vector<char>> present_e(std::string(name) + "-present");
    auto compute_tt = detail::make_norm_compute<T, NDIM>(fns, K, input, norm_e, std::string(name), enable_batching,
                                                         batch_pool, present_e, false);

    auto reduce_tt = make_norm_reduce<T, NDIM>(fns, norm_e, result, std::string(name), procmap);

    // set maps if provided
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
      compute_tt->set_keymap(procmap);
    }
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) {
      compute_tt->set_devicemap(devicemap);
    }
#ifndef MRA_ENABLE_HOST
    if (enable_batching) {
      compute_tt->set_batch_matcher([](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; }, max_batch_size);
    }
#endif // MRA_ENABLE_HOST

    auto ins = std::make_tuple(compute_tt->template in<0>());
    auto outs = std::make_tuple(reduce_tt->template out<1>());
    std::vector<std::unique_ptr<ttg::TTBase>> ops(3);
    ops[0] = std::move(compute_tt);
    ops[1] = std::move(reduce_tt);
    ops[2] = detail::make_unused_sink(present_e, std::string(name) + "-present-unused");

    return make_ttg(std::move(ops), ins, outs, name);
  }
  /**
   * The squared norms of the functions of a set in compressed form summed over the subtree
   * below every node, including the node itself: at a key below the root, the squared norm
   * of the difference coefficients of each function at and below it (compressed nodes below
   * the root hold no scaling coefficients), madness::FunctionNode::get_dnorm_tree() squared.
   * The values are sent to `tree` at every key of the input, as a std::vector<T> per key
   * (empty: zero for all functions), as the reduction toward the root reaches the key: the
   * key's whole subtree has been read by then. The nodes of `input` are only read.
   *
   * With `present`, which functions have a node at each key (for make_norm_tree_select) is sent
   * there, see detail::make_norm_compute; with `norms`, the norms of the functions (the square
   * roots of the sums at the root) are sent at the root once the whole tree is summed, as
   * make_norm sends them.
   */
  template <typename T, Dimension NDIM, typename FunctionSetT,
            typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_norm_tree(const std::shared_ptr<FunctionSetT>& fns,
                      size_type K,
                      ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> input,
                      ttg::Edge<mra::Key<NDIM>, std::vector<T>> tree,
                      const std::string& name = "norm_tree",
                      ProcMap procmap = {},
                      DeviceMap devicemap = {},
                      std::optional<ttg::Edge<mra::Key<NDIM>, std::vector<char>>> present = {},
                      std::optional<ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>>> norms = {}) {
    using norm_vector_type = std::vector<T>;
    static constexpr const int num_children = mra::Key<NDIM>::num_children();
    ttg::Edge<mra::Key<NDIM>, norm_vector_type> norm_e(name + "-norms");

    const std::size_t max_batch_size = mra::get_batch_size();
    const bool enable_batching = mra::batching_enabled();
#ifndef MRA_ENABLE_HOST
    std::shared_ptr<detail::GroupedBatchPoolRegistry<detail::NormBatchArg<T, NDIM>>> batch_pool;
    if (enable_batching) {
      batch_pool = detail::shared_pool_registry<detail::NormBatchArg<T, NDIM>>(max_batch_size);
    }
#else  // MRA_ENABLE_HOST
    std::nullptr_t batch_pool = nullptr; // never used, only captured
#endif // MRA_ENABLE_HOST

    /* outputs not asked for go to sinks (nothing is sent on them) */
    const bool send_present = present.has_value(), send_norms = norms.has_value();
    if (!present) present.emplace(name + "-present");
    if (!norms) norms.emplace(name + "-result");
    auto compute_tt = detail::make_norm_compute<T, NDIM>(fns, K, input, norm_e, name, enable_batching, batch_pool,
                                                         *present, send_present);

    /* the sum over the subtree of the key: out at the key, and up to the parent (at the root,
     * also the norms if asked for) */
    auto reduce_fn = [fns, send_norms](const mra::Key<NDIM>& key, norm_vector_type&& normsq) {
      if (key.level() > 0) {
        ttg::send<0>(key.parent(), normsq);
      } else if (send_norms) {
        const size_type N = fns->num_functions(key);
        auto result = mra::DenseTensor<T, 1>(N);
        T* ptr = result.buffer().host_ptr();
        for (size_type j = 0; j < N; ++j) ptr[j] = normsq.empty() ? T(0) : std::sqrt(normsq[j]);
        ttg::send<2>(key, std::move(result));
      }
      ttg::send<1>(key, std::move(normsq));
    };

    auto reduce_tt = ttg::make_tt(std::move(reduce_fn), ttg::edges(norm_e),
                                  ttg::edges(norm_e, tree, *norms),
                                  name + "-reduce", {"norms"}, {"parent", "tree", "result"});
    reduce_tt->template set_input_reducer<0>([](norm_vector_type& a, const norm_vector_type& b) {
      detail::add_normsq(a, b);
    }, 1 + num_children);

    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
      compute_tt->set_keymap(procmap);
      reduce_tt->set_keymap(procmap);
    }
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) {
      compute_tt->set_devicemap(devicemap);
    }
#ifndef MRA_ENABLE_HOST
    if (enable_batching) {
      compute_tt->set_batch_matcher([](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; }, max_batch_size);
    }
#endif // MRA_ENABLE_HOST

    std::vector<std::unique_ptr<ttg::TTBase>> ops(2);
    ops[0] = std::move(compute_tt);
    ops[1] = std::move(reduce_tt);
    if (!send_present) ops.push_back(detail::make_unused_sink(*present, name + "-present-unused"));
    if (!send_norms) ops.push_back(detail::make_unused_sink(*norms, name + "-result-unused"));
    return ops;
  }

  /** which functions have a node at `key`, from the presence make_norm_tree sent there (N per child) */
  template <Dimension NDIM>
  inline const char* norm_tree_present(const mra::Key<NDIM>& key, const std::vector<char>& present) {
    const std::size_t N = present.size() / mra::Key<NDIM>::num_children();
    return present.data() + (key.level() == 0 ? 0 : std::size_t(key.childindex())*N);
  }

  /**
   * The norm tree (make_norm_tree) of a selection of a set of functions, out_p = in_{cols[p]},
   * from the norm tree of the set and its presence (make_norm_tree with `present`), without
   * computing any norm: the sums of function cols[p] at every key where some selected function
   * has a node. Those are the keys of a transform of the set by a matrix with a single non-zero
   * per column (column p selecting function cols[p]), so this stands in for the norm tree of
   * such a transform (see make_multiply_compressed's norm-tree inputs). A host task per key.
   */
  template <typename T, Dimension NDIM, typename ProcMap = ttg::Void>
  auto make_norm_tree_select(std::vector<size_type> cols,
                             ttg::Edge<mra::Key<NDIM>, std::vector<T>> tree_in,
                             ttg::Edge<mra::Key<NDIM>, std::vector<char>> present_in,
                             ttg::Edge<mra::Key<NDIM>, std::vector<T>> tree_out,
                             const std::string& name = "norm_tree_select",
                             ProcMap procmap = {}) {
    using norm_vector_type = std::vector<T>;
    auto select_fn = [cols = std::move(cols), name](const mra::Key<NDIM>& key, const norm_vector_type& normsq,
                                                    const std::vector<char>& present) {
      const size_type N = present.size() / mra::Key<NDIM>::num_children();
      const char* here = norm_tree_present(key, present);
      bool any = false;
      for (size_type c : cols) {
        if (c >= N) throw std::runtime_error(name + ": a selected function that is not in the set");
        any = any || here[c];
      }
      if (!any) return;   // no selected function, so no node of the selection, here
      norm_vector_type out;
      if (!normsq.empty()) {
        out.resize(cols.size());
        for (std::size_t p = 0; p < cols.size(); ++p) out[p] = normsq[cols[p]];
      }
      ttg::send<0>(key, std::move(out));
    };
    auto tt = ttg::make_tt(std::move(select_fn), ttg::edges(tree_in, present_in), ttg::edges(tree_out),
                           name, {"tree", "present"}, {"tree"});
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
    return tt;
  }
} // namespace mra

#endif // MRA_TASKS_NORM_H
