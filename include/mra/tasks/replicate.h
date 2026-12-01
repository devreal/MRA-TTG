#ifndef MRA_TASKS_REPLICATE_H
#define MRA_TASKS_REPLICATE_H

#include <array>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <string>
#include <vector>

#include <ttg.h>
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/tensor/functionnode.h"

/**
 * Moving the nodes of sets of functions between groups: a node is the same, at the same
 * position, in another group (a different key, so other tasks and processes).
 */

namespace mra {

  /**
   * Send each node of a set, read-only, to the same position in the groups targets(b), b the
   * group of the node (none: the node is dropped). TTG sends a node once to every process that
   * receives it, so each process group gets one copy, shared by its tasks. The input is only
   * read: it may come from a FunctionVector fed with keep. A device task, though it does no
   * device work, so that a node on a device is not pushed out to the host.
   *
   * targets: a callable FunctionGroup -> std::vector<FunctionGroup>.
   */
  template <typename T, Dimension NDIM, typename Targets, typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_regroup(ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> in,
                    ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> out,
                    Targets targets,
                    const std::string& name = "regroup",
                    ProcMap procmap = {},
                    DeviceMap devicemap = {})
  {
    using node_type = FunctionsCompressedNode<T, NDIM>;
    auto fn = [targets](const Key<NDIM>& key, const node_type& node) -> TASKTYPE {
      const std::vector<FunctionGroup> to = targets(key.group());
      if (!to.empty()) {
        std::vector<Key<NDIM>> keys;
        keys.reserve(to.size());
        for (FunctionGroup b : to) keys.push_back(Key<NDIM>(b, key.level(), key.translation()));
#ifndef MRA_ENABLE_HOST
        co_await ttg::device::broadcast<0>(std::move(keys), node);
#else  // MRA_ENABLE_HOST
        ttg::broadcast<0>(std::move(keys), node);
#endif // MRA_ENABLE_HOST
      }
#ifndef MRA_ENABLE_HOST
      co_return;
#endif // MRA_ENABLE_HOST
    };
    auto tt = ttg::make_tt<Space>(std::move(fn), ttg::edges(in), ttg::edges(out), name, {"input"}, {"output"});
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) tt->set_devicemap(devicemap);
    return tt;
  }

  /**
   * As make_regroup, with several outputs: route(b) gives, for the nodes of group b, the output
   * they go to and the groups there (an output out of range, or no groups: the node is
   * dropped). One task sends each node on, e.g., to either operand of a gaxpy or past it, where
   * one make_regroup per output would each receive every node.
   *
   * route: a callable FunctionGroup -> std::pair<int, std::vector<FunctionGroup>>.
   */
  template <std::size_t NOUT, typename T, Dimension NDIM, typename Route, typename ProcMap = ttg::Void,
            typename DeviceMap = ttg::Void>
  auto make_route(ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> in,
                  std::array<ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>>, NOUT> outs,
                  Route route,
                  const std::string& name = "route",
                  ProcMap procmap = {},
                  DeviceMap devicemap = {})
  {
    using node_type = FunctionsCompressedNode<T, NDIM>;
    auto fn = [route](const Key<NDIM>& key, const node_type& node) -> TASKTYPE {
      const auto [o, to] = route(key.group());
      if (o >= 0 && std::size_t(o) < NOUT && !to.empty()) {
        std::vector<Key<NDIM>> keys;
        keys.reserve(to.size());
        for (FunctionGroup b : to) keys.push_back(Key<NDIM>(b, key.level(), key.translation()));
#ifndef MRA_ENABLE_HOST
        auto sends = ttg::device::forward();
        [&]<std::size_t... I>(std::index_sequence<I...>) {
          ([&] { if (o == int(I)) sends.push_back(ttg::device::broadcast<I>(std::move(keys), node)); }(), ...);
        }(std::make_index_sequence<NOUT>{});
        co_await std::move(sends);
#else  // MRA_ENABLE_HOST
        [&]<std::size_t... I>(std::index_sequence<I...>) {
          ([&] { if (o == int(I)) ttg::broadcast<I>(std::move(keys), node); }(), ...);
        }(std::make_index_sequence<NOUT>{});
#endif // MRA_ENABLE_HOST
      }
#ifndef MRA_ENABLE_HOST
      co_return;
#endif // MRA_ENABLE_HOST
    };
    auto tt = std::apply([&](auto&... e) { return ttg::make_tt<Space>(std::move(fn), ttg::edges(in), ttg::edges(e...), name); },
                         outs);
    if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
    if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) tt->set_devicemap(devicemap);
    return tt;
  }

  /**
   * Replicate a set of functions held in group 0 into every group 0 ... num_groups - 1, for
   * functions that the functions of every group of another set need, e.g., a potential applied
   * to all orbitals (make_multiply_compressed with a single factor). See make_regroup.
   */
  template <typename T, Dimension NDIM, typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_replicate(ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> in,
                      ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> out,
                      FunctionGroup num_groups,
                      const std::string& name = "replicate",
                      ProcMap procmap = {},
                      DeviceMap devicemap = {})
  {
    if (num_groups < 1) throw std::invalid_argument(name + ": need at least one group");
    auto targets = [num_groups, name](FunctionGroup b) {
      if (b != 0) throw std::runtime_error(name + ": the input must be in group 0");
      std::vector<FunctionGroup> all(num_groups);
      for (FunctionGroup t = 0; t < num_groups; ++t) all[t] = t;
      return all;
    };
    return make_regroup<T, NDIM>(in, out, targets, name, procmap, devicemap);
  }

  /**
   * Take the functions of group `from` of a set into group `to` of another, the nodes of other
   * groups dropped. One instance per group, followed by gaxpys across them, sums the functions
   * of all groups into one group, e.g., the partial densities of the groups of the orbitals;
   * gaxpy reconciles their trees. See make_regroup.
   */
  template <typename T, Dimension NDIM, typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
  auto make_take_group(ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> in,
                       ttg::Edge<Key<NDIM>, FunctionsCompressedNode<T, NDIM>> out,
                       FunctionGroup from, FunctionGroup to = 0,
                       const std::string& name = "take_group",
                       ProcMap procmap = {},
                       DeviceMap devicemap = {})
  {
    auto targets = [from, to](FunctionGroup b) { return b == from ? std::vector<FunctionGroup>{to} : std::vector<FunctionGroup>{}; };
    return make_regroup<T, NDIM>(in, out, targets, name, procmap, devicemap);
  }

} // namespace mra

#endif // MRA_TASKS_REPLICATE_H
