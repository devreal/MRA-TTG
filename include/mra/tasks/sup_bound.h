#ifndef MRA_TASKS_SUP_BOUND_H
#define MRA_TASKS_SUP_BOUND_H

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <vector>
#include <ttg.h>
#include "mra/misc/device_wait.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/functionset.h"
#include "mra/tensor/tensor.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/functionnode.h"
#include "mra/kernels/sup_bound.h"

#include <ttg/serialization/backends.h>
#include <ttg/serialization/std/vector.h>

namespace mra {

  /** make_sup_bound_tree's value for a function whose tree does not reach the box */
  template <typename T>
  inline constexpr T sup_bound_undefined = T(-1);

  namespace detail {
    /** the elementwise max of two sup-bound vectors (empty: undefined for every function) */
    template <typename T>
    void max_sup_bound(std::vector<T>& a, const std::vector<T>& b) {
      if (b.empty()) return;
      if (a.empty()) {
        a = b;
        return;
      }
      assert(a.size() == b.size());
      for (std::size_t j = 0; j < a.size(); ++j) a[j] = std::max(a[j], b[j]);
    }
  } // namespace detail

  /**
   * Bounds on the largest magnitude of each function of a set inside every box of its tree, from
   * the scaling coefficients of the reconstructed nodes on `input` (cf. madness/mra/supbound.h and
   * madness::FunctionImpl::sup_bound_map): at a node where function i is a leaf,
   *
   *     2^{NDIM n/2} V^{-1/2} sum_j |c_ij| prod_d sqrt(2 j_d + 1)
   *
   * (V the cell volume), rigorous; where it has children, the max over them; where its tree ended
   * above (LeafStatus::Invalid), sup_bound_undefined: the bound of the box is then that of the
   * ancestor where the function is a leaf. The values go to `tree` at every key of the input, as a
   * std::vector<T> per key (empty: undefined for every function), once the key's subtree has been
   * read. The nodes of `input` are only read.
   */
  template <typename T, Dimension NDIM, typename FunctionSetT,
            typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_sup_bound_tree(const std::shared_ptr<FunctionSetT>& fns,
                           ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>> input,
                           ttg::Edge<mra::Key<NDIM>, std::vector<T>> tree,
                           const T cell_volume,
                           const std::string& name = "sup_bound_tree",
                           ProcMap procmap = {},
                           DeviceMap devicemap = {}) {
    using bound_vector_type = std::vector<T>;
    static constexpr const int num_children = mra::Key<NDIM>::num_children();
    ttg::Edge<mra::Key<NDIM>, bound_vector_type> bound_e(name + "-bounds");
    const T inv_sqrt_volume = T(1) / std::sqrt(cell_volume);

    /**
     * The bounds of the functions that are leaves at this node, to the reduction at the same
     * key; a node without children stands in for each of its (missing) children with an empty
     * vector, as make_norm_tree's compute task does.
     */
    auto compute_fn = [fns, inv_sqrt_volume](const mra::Key<NDIM>& key,
                                             const mra::FunctionsReconstructedNode<T, NDIM>& in) -> TASKTYPE {
      const size_type N = fns->num_functions(key);
      bound_vector_type bounds(N, sup_bound_undefined<T>);
      bool any_leaf = false, any_leaf_data = false;
      for (size_type i = 0; i < N; ++i) {
        if (!in.is_leaf(i)) continue;
        any_leaf = true;
        bounds[i] = T(0); // a leaf without coefficients: the function vanishes in the box
        if (!in.empty() && !in.is_zero(i)) any_leaf_data = true;
      }
      if (any_leaf_data) {
        /* the kernel writes every function's entry, no need to sync the tensor in */
        auto sums = mra::DenseTensor<T, 1>(N, ttg::scope::SyncOut);
#ifndef MRA_ENABLE_HOST
        co_await ttg::device::select(in.coeffs().buffer(), sums.buffer());
#endif // MRA_ENABLE_HOST
        submit_sup_bound_kernel<NDIM>(in.coeffs().current_view(), N, sums.current_view(),
                                      ttg::device::current_stream());
#ifndef MRA_ENABLE_HOST
        MRA_WAIT_FINAL(sums.buffer());
#endif // MRA_ENABLE_HOST
        const T* s = sums.buffer().host_ptr();
        const T scale = std::pow(T(2), T(0.5) * T(NDIM) * T(key.level())) * inv_sqrt_volume;
        for (size_type i = 0; i < N; ++i) {
          if (in.is_leaf(i)) bounds[i] = s[i] * scale;
        }
      }
      if (!any_leaf) bounds.clear(); // undefined for every function

      const bool has_children = in.any_have_children();
#ifndef MRA_ENABLE_HOST
      auto sends = ttg::device::forward(ttg::device::send<0>(key, std::move(bounds)));
      if (!has_children) {
        std::vector<mra::Key<NDIM>> missing(num_children, key);
        sends.push_back(ttg::device::broadcast<0>(std::move(missing), bound_vector_type{}));
      }
      co_await std::move(sends);
#else  // MRA_ENABLE_HOST
      ttg::send<0>(key, std::move(bounds));
      if (!has_children) {
        for (int c = 0; c < num_children; ++c) ttg::send<0>(key, bound_vector_type{});
      }
#endif // MRA_ENABLE_HOST
    };
    auto compute_tt = ttg::make_tt<Space>(std::move(compute_fn), ttg::edges(input), ttg::edges(bound_e),
                                          name + "-compute", {"input"}, {"bounds"});

    /* the max over the subtree of the key: out at the key, and up to the parent */
    auto reduce_fn = [](const mra::Key<NDIM>& key, bound_vector_type&& bounds) {
      if (key.level() > 0) {
        ttg::send<0>(key.parent(), bounds);
      }
      ttg::send<1>(key, std::move(bounds));
    };
    auto reduce_tt = ttg::make_tt(std::move(reduce_fn), ttg::edges(bound_e), ttg::edges(bound_e, tree),
                                  name + "-reduce", {"bounds"}, {"parent", "tree"});
    reduce_tt->template set_input_reducer<0>([](bound_vector_type& a, const bound_vector_type& b) {
      detail::max_sup_bound(a, b);
    }, 1 + num_children);

    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
      compute_tt->set_keymap(procmap);
      reduce_tt->set_keymap(procmap);
    }
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) {
      compute_tt->set_devicemap(devicemap);
    }

    std::vector<std::unique_ptr<ttg::TTBase>> ops(2);
    ops[0] = std::move(compute_tt);
    ops[1] = std::move(reduce_tt);
    return ops;
  }
} // namespace mra

#endif // MRA_TASKS_SUP_BOUND_H
