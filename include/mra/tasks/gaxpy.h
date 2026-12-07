#ifndef MRA_TASKS_GAXPY_H
#define MRA_TASKS_GAXPY_H

#include <algorithm>
#include <any>
#include <optional>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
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

  /**
   * The index maps of make_gaxpy_indexed: out_j = a A_{ia[j]} + b B_{ib[j]}, j < ia.size()
   * (== ib.size()); a negative index leaves that term out.
   */
  struct GaxpyIndexMaps {
    std::vector<std::int32_t> ia, ib;
    size_type size() const { return ia.size(); }
  };

  /**
   * make_gaxpy with operands taken from sets A and B by index (GaxpyIndexMaps):
   *   out_j = scalarA * A_{ia[j]} + scalarB * B_{ib[j]},
   * e.g., a selection of A added to B (ib the identity), or B placed into A (ia the
   * identity, ib -1 outside the placed functions). The operands are read in place, without
   * forming the selections. The sets and the result must each be in one group.
   *
   * The tree of out_j is the union of the trees of its terms. Where an operand continues
   * only in functions that no output takes, the task of the key below takes its node without
   * output: the other operand's balancing edge then carries a node without functions (a drain
   * node) instead of an empty node, and the drain is passed on down that subtree. That needs
   * one of the operands to have every function taken by some output (checked), so that the
   * two cannot both continue where no output does.
   *
   * With forward, an operand node is passed on unchanged where its map is the identity, its
   * scalar is 1 and the other operand has no node with children (see make_gaxpy).
   *
   * With normsq_out, the squared norms of the output functions at every output node are
   * computed by the kernel that forms the node and sent at its key, and an empty vector at the
   * key for every child without an output node: the input of make_norm_reduce, which sums
   * them up the tree into the norms of the outputs (as make_norm computes them from the
   * result). No node is forwarded then. Needs results_via_slot() on a device.
   */
  template<typename T, mra::Dimension NDIM, typename FunctionSetA, typename FunctionSetB, typename FunctionSetOut,
           typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_gaxpy_indexed(const T scalarA, const T scalarB,
                          const std::shared_ptr<FunctionSetA>& fnsA,
                          const std::shared_ptr<FunctionSetB>& fnsB,
                          const std::shared_ptr<FunctionSetOut>& fnsOut,
                          std::shared_ptr<const GaxpyIndexMaps> maps,
                          const size_t K,
                          ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in1,
                          ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> in2,
                          ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>> out,
                          const char* name = "gaxpy_indexed",
                          ProcMap procmap = {},
                          DeviceMap devicemap = {},
                          bool forward = true,
                          std::optional<ttg::Edge<mra::Key<NDIM>, std::vector<T>>> normsq_out = std::nullopt)
  {
    using node_type = mra::FunctionsCompressedNode<T, NDIM>;
    using normsq_type = std::vector<T>;
    const std::string sname(name);
    const bool with_norms = normsq_out.has_value();
    ttg::Edge<mra::Key<NDIM>, normsq_type> normsq_edge = with_norms ? *normsq_out : ttg::Edge<mra::Key<NDIM>, normsq_type>();
    if (with_norms) forward = false; /* a forwarded node has no computed norms */
#ifndef MRA_ENABLE_HOST
    if (with_norms && !detail::results_via_slot()) {
      throw std::runtime_error(sname + ": the norms of the outputs need results_via_slot()");
    }
#endif
    if (fnsA->num_groups() != 1 || fnsB->num_groups() != 1 || fnsOut->num_groups() != 1) {
      throw std::runtime_error(sname + ": the sets must be in one group");
    }
    const size_type NA = fnsA->num_functions(), NB = fnsB->num_functions(), M = fnsOut->num_functions();
    if (!maps || maps->ia.size() != M || maps->ib.size() != M) {
      throw std::runtime_error(sname + ": the index maps must have one entry per output function");
    }
    std::vector<char> usedA(NA, 0), usedB(NB, 0);
    for (size_type j = 0; j < M; ++j) {
      const std::int32_t ia = maps->ia[j], ib = maps->ib[j];
      if (ia >= std::int32_t(NA) || ib >= std::int32_t(NB)) {
        throw std::runtime_error(sname + ": an index map names a function that is not in its set");
      }
      if (ia >= 0) usedA[ia] = 1;
      if (ib >= 0) usedB[ib] = 1;
    }
    const bool allA = std::all_of(usedA.begin(), usedA.end(), [](char u) { return u != 0; });
    const bool allB = std::all_of(usedB.begin(), usedB.end(), [](char u) { return u != 0; });
    if (!allA && !allB) {
      throw std::runtime_error(sname + ": every function of one of the operands must be taken by an output");
    }
    auto identity = [M](const std::vector<std::int32_t>& m, size_type N) {
      if (N != M) return false;
      for (size_type j = 0; j < M; ++j) if (m[j] != std::int32_t(j)) return false;
      return true;
    };
    const bool fwdA = forward && scalarA == T(1) && identity(maps->ia, NA);
    const bool fwdB = forward && scalarB == T(1) && identity(maps->ib, NB);
    /* ia then ib, as the kernel reads them */
    auto dev_maps = std::make_shared<std::vector<std::int32_t>>(maps->ia);
    dev_maps->insert(dev_maps->end(), maps->ib.begin(), maps->ib.end());

    ttg::Edge<mra::Key<NDIM>, node_type> S1, S2; // to balance trees, and to drain

    const std::size_t max_batch_size = mra::get_batch_size();
#ifndef MRA_ENABLE_HOST
    if (!mra::batching_enabled()) {
      throw std::runtime_error(sname + ": needs batching (the index maps are staged with a batch)");
    }
    auto batch_pool = detail::shared_pool_registry<detail::GaxpyIndexedBatchArg<T, NDIM>>(max_batch_size);
#else  // MRA_ENABLE_HOST
    std::nullptr_t batch_pool = nullptr; // never used, only captured
#endif // MRA_ENABLE_HOST

    auto func = [K, scalarA, scalarB, batch_pool, maps, dev_maps, NA, NB, M, fwdA, fwdB, with_norms](
              const mra::Key<NDIM>& key, const node_type& t1, const node_type& t2) -> TASKTYPE {
#ifndef MRA_ENABLE_HOST
      auto sends = ttg::device::forward();
      auto send_out = [&]<typename S>(S&& o){ sends.push_back(ttg::device::send<0>(key, std::forward<S>(o))); };
      auto broadcast = [&]<std::size_t I>(std::vector<mra::Key<NDIM>>&& keys, node_type&& node) {
        sends.push_back(ttg::device::broadcast<I>(std::move(keys), std::move(node)));
      };
      auto send_normsq = [&](normsq_type&& v) { sends.push_back(ttg::device::send<3>(key, std::move(v))); };
#else
      auto send_out = [&]<typename S>(S&& o){ ttg::send<0>(key, std::forward<S>(o)); };
      auto broadcast = [&]<std::size_t I>(std::vector<mra::Key<NDIM>>&& keys, node_type&& node) {
        ttg::broadcast<I>(std::move(keys), std::move(node));
      };
      auto send_normsq = [&](normsq_type&& v) { ttg::send<3>(key, std::move(v)); };
#endif
      /* a drain node (no functions) on one side: no output continues below the parent; pass
       * the drain on to the children where the other operand continues */
      const bool drain1 = (t1.count() == 0), drain2 = (t2.count() == 0);
      if (drain1 || drain2) {
        const node_type& real = drain1 ? t2 : t1;
        std::vector<mra::Key<NDIM>> to;
        for (auto child : children(key)) {
          if (!real.is_all_child_leaf(child)) to.push_back(child);
        }
        if (!to.empty()) {
          if (drain1) broadcast.template operator()<1>(std::move(to), node_type(key));
          else        broadcast.template operator()<2>(std::move(to), node_type(key));
        }
      } else {
      auto leafA = [&](size_type j, int c) { const auto i = maps->ia[j]; return i < 0 || t1.is_child_leaf(i, c); };
      auto leafB = [&](size_type j, int c) { const auto i = maps->ib[j]; return i < 0 || t2.is_child_leaf(i, c); };

      const bool e1 = t1.empty(), e2 = t2.empty();
      /* the outputs with a non-zero term */
      std::vector<char> nonzero(M, 0);
      size_type n_nonzero = 0;
      if (!e1 || !e2) {
        for (size_type j = 0; j < M; ++j) {
          const auto ia = maps->ia[j], ib = maps->ib[j];
          if ((!e1 && ia >= 0 && t1.is_nonzero(ia)) || (!e2 && ib >= 0 && t2.is_nonzero(ib))) {
            nonzero[j] = 1;
            ++n_nonzero;
          }
        }
      }
      if (n_nonzero == 0) {
        /* no coefficients: an empty node (also where the inputs have only functions no
         * output takes, or zero ones) */
        node_type o(key, M);
        for (size_type j = 0; j < M; ++j)
          for (int c = 0; c < Key<NDIM>::num_children(); ++c) o.set_child_leaf(j, c, leafA(j, c) && leafB(j, c));
        send_out(std::move(o));
        if (with_norms) send_normsq(normsq_type{});
      } else if (fwdA && e2 && t2.is_all_child_leaf()) {
        send_out(t1);
      } else if (fwdB && e1 && t1.is_all_child_leaf()) {
        send_out(t2);
      } else {
        SparsityInfo sparsity(M, SparsityInfo::InitType::AllZero);
        for (size_type j = 0; j < M; ++j) if (nonzero[j]) sparsity.set_nonzero(j);
        node_type o(key, sparsity, K, ttg::scope::Allocate);
        for (size_type j = 0; j < M; ++j)
          for (int c = 0; c < Key<NDIM>::num_children(); ++c) o.set_child_leaf(j, c, leafA(j, c) && leafB(j, c));

#ifndef MRA_ENABLE_HOST
        auto input = ttg::device::Input(o.coeffs().buffer());
        if (!e1) input.add(t1.coeffs().buffer());
        if (!e2) input.add(t2.coeffs().buffer());
        co_await ttg::device::select(input);
#endif
        auto t1_view = t1.coeffs().current_view();
        auto t2_view = t2.coeffs().current_view();
        auto out_view = o.coeffs().current_view();
        /* the squared norms of the outputs, filled by the kernel through the batch's slot */
        normsq_type normsq(with_norms ? M : 0);
        T* normsq_ptr = with_norms ? normsq.data() : nullptr;
#ifndef MRA_ENABLE_HOST
        auto batch = co_await ttg::device::coop<mra::Key<NDIM>>(t1_view, t2_view, out_view, M, o.coeffs(), n_nonzero,
                                                                normsq_ptr);
        detail::submit_gaxpy_indexed_batch_leader<T, NDIM>(batch, *batch_pool, scalarA, scalarB, *dev_maps, K);
        /* as make_gaxpy: the members prepare their sends once the batch completed */
        MRA_WAIT_FINAL();
#else
        for (size_type j = 0; j < M; ++j) {
          if (!nonzero[j]) continue;
          auto r = out_view(j);
          const auto ia = maps->ia[j], ib = maps->ib[j];
          const T* none = nullptr;
          auto a = (ia >= 0) ? std::as_const(t1_view)(size_type(ia)) : DenseTensorView<const T, NDIM>(none, r.dims());
          auto b = (ib >= 0) ? std::as_const(t2_view)(size_type(ib)) : DenseTensorView<const T, NDIM>(none, r.dims());
          detail::gaxpy_kernel_impl<T, NDIM>(a, b, r, scalarA, scalarB);
          if (normsq_ptr) {
            T sq = T(0);
            for (size_type e = 0; e < r.size(); ++e) sq += r[e]*r[e];
            normsq_ptr[j] = sq;
          }
        }
#endif
        send_out(std::move(o));
        if (with_norms) send_normsq(std::move(normsq));
      }

      /* the children: balance where one operand ends and an output continues; drain the
       * operand that continues where no output does */
      std::vector<mra::Key<NDIM>> empty1, empty2, drain_1, drain_2;
      size_type missing = 0; // children without an output node
      for (auto child : children(key)) {
        const int c = child.childindex();
        const bool cont1 = !t1.is_all_child_leaf(child), cont2 = !t2.is_all_child_leaf(child);
        bool live = false;
        for (size_type j = 0; j < M && !live; ++j) live = !(leafA(j, c) && leafB(j, c));
        if (!live) ++missing;
        if (!cont1 && !cont2) continue;
        if (live) {
          if (!cont1) empty1.push_back(child);
          if (!cont2) empty2.push_back(child);
        } else {
          assert(!(cont1 && cont2)); /* one operand has all its functions taken (checked) */
          if (cont1) drain_2.push_back(child);
          else       drain_1.push_back(child);
        }
      }
      if (!empty1.empty()) broadcast.template operator()<1>(std::move(empty1), node_type(key, NA));
      if (!empty2.empty()) broadcast.template operator()<2>(std::move(empty2), node_type(key, NB));
      if (!drain_1.empty()) broadcast.template operator()<1>(std::move(drain_1), node_type(key));
      if (!drain_2.empty()) broadcast.template operator()<2>(std::move(drain_2), node_type(key));
      /* the reduction at this key expects one contribution per child: none comes from a
       * child without an output node */
      if (with_norms) for (size_type i = 0; i < missing; ++i) send_normsq(normsq_type{});
      } // not drained
#ifndef MRA_ENABLE_HOST
      co_await std::move(sends);
#endif
    };

    auto tt = ttg::make_tt<Space>(std::move(func),
                                  ttg::edges(ttg::fuse(S1, in1), ttg::fuse(S2, in2)),
                                  ttg::edges(out, S1, S2, normsq_edge), name,
                                  {"in1", "in2"},
                                  {"out", "S1", "S2", "normsq"});
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) tt->set_devicemap(devicemap);
#ifndef MRA_ENABLE_HOST
    tt->set_batch_matcher([](const mra::Key<NDIM>&, const mra::Key<NDIM>&) { return true; }, max_batch_size);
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
