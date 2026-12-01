#ifndef MRA_TASKS_FUNCTIONVECTOR_H
#define MRA_TASKS_FUNCTIONVECTOR_H

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <ttg.h>
#include "mra/misc/function_groups.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/tensor/functionnode.h"

namespace mra {

  /**
   * A vector of N functions in compressed form that outlives graph executions.
   *
   * The nodes produced by one graph are stored with make_store() and fed into a
   * later graph with make_feed(). The nodes are moved in and out, never copied,
   * so their coefficient buffers stay wherever TTG left them: on a device build
   * the data stays in device memory (unless evicted by TTG) and does not travel
   * through the host between graphs.
   *
   * Every process holds the nodes that were stored on it, i.e., whatever the
   * keymap of the store task assigned to it. Feeding sends each process's nodes
   * from that process. Pass the store and the feed the process and device maps of
   * the tasks producing and consuming the nodes. A feed with a different process
   * map than the store moves each node to its new process, where the next store
   * keeps it: redistributing a vector takes a feed and a store.
   *
   * Only compressed (not non-standard) trees are supported.
   *
   * Within one graph, a vector may be fed and stored to as long as make_feed()
   * is called first: feeding without `keep` takes the nodes out of the vector
   * when the graph is built, so the vector is empty and ready for new nodes when
   * it executes. A vector fed with `keep` must not be stored to in the same graph.
   *
   * Nodes are not copyable, so a node fed with `keep` may only be read by the
   * graph: putting it back takes it over, and TTG cannot hand the same node to a
   * second task that takes it over. That includes tasks downstream of operations
   * that forward an input node unchanged, e.g., make_gaxpy forwards a node whose
   * scalar is 1 where the other operand is empty, so a kept node must not reach
   * a store (or make_truncate) that way.
   */
  template <typename T, Dimension NDIM>
  class FunctionVector {
  public:
    using node_type = FunctionsCompressedNode<T, NDIM>;
    using key_type = Key<NDIM>;
    using map_type = std::map<key_type, node_type>;

  private:
    struct Impl {
      size_type size = 0;
      std::shared_ptr<const FunctionGroupLayout> layout;   // of the stored functions, null if never stored
      map_type nodes;
      std::mutex mtx;

      void insert(const key_type& key, node_type&& node, const std::string& name) {
        if (node.is_ns()) {
          throw std::runtime_error(name + ": FunctionVector only holds compressed, not non-standard, nodes");
        }
        std::lock_guard<std::mutex> lock(mtx);
        auto [it, inserted] = nodes.emplace(key, std::move(node));
        if (!inserted) {
          throw std::runtime_error(name + ": node stored twice");
        }
        reset_ttg_state(it->second);
      }

      /**
       * A node is its own TTG data copy (it derives from ttg::TTValue), and moving it
       * carries over the bookkeeping of the copy it was moved from: the number of
       * readers (or the mark of a task about to modify it), the deferred writer, and
       * the reference count. Taken out of the graph that state is stale, and a node
       * fed into a later graph would start out as if a task were writing to it.
       * Reset it to that of a newly constructed node.
       */
      static void reset_ttg_state(node_type& node) {
        node.reset_readers();   // modified by a task -> one reader
        while (node.num_readers() > 1) node.template decrement_readers<false>();
        while (node.num_readers() < 1) node.template increment_readers<false>();
        node.set_next_task(nullptr);
        while (node.num_ref() > 1) node.drop_ref();
        while (node.num_ref() < 1) node.add_ref();
      }
    };
    /* heap-allocated so that the tasks of a graph can hold on to it while the vector is moved */
    std::unique_ptr<Impl> m_impl;

  public:
    explicit FunctionVector(size_type N = 0)
    : m_impl(std::make_unique<Impl>())
    {
      m_impl->size = N;
    }

    FunctionVector(FunctionVector&&) = default;
    FunctionVector& operator=(FunctionVector&&) = default;
    FunctionVector(const FunctionVector&) = delete;
    FunctionVector& operator=(const FunctionVector&) = delete;

    /// number of functions
    size_type size() const { return m_impl->size; }

    /// the groups of the functions, as stored (null before the first store)
    const std::shared_ptr<const FunctionGroupLayout>& layout() const { return m_impl->layout; }

    /// number of nodes held by this process
    size_type num_local_nodes() const { return m_impl->nodes.size(); }

    /// true if this process holds no nodes
    bool empty() const { return m_impl->nodes.empty(); }

    /// drop all nodes held by this process
    void clear() { m_impl->nodes.clear(); }

    /// call f(key, node) for every node held by this process (not while a graph using the vector executes)
    template <typename Fn>
    void for_each_local_node(Fn&& f) const {
      for (const auto& [key, node] : m_impl->nodes) f(key, node);
    }

    /**
     * Store the nodes arriving on `in`. The vector must be empty (or have been
     * fed without `keep` in the same graph) and takes the size `N` and the groups
     * of `layout` (by default one group of all functions).
     * The task is a deferred writer: it takes the nodes over once all other
     * consumers of `in` are done with them, without copying.
     */
    template <typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
    auto make_store(ttg::Edge<key_type, node_type>& in, size_type N, const std::string& name = "store",
                    ProcMap procmap = {}, DeviceMap devicemap = {},
                    std::shared_ptr<const FunctionGroupLayout> layout = nullptr) {
      if (!empty()) {
        throw std::runtime_error(name + ": FunctionVector must be empty before storing into it");
      }
      if (!layout) layout = std::make_shared<const FunctionGroupLayout>(FunctionGroupLayout::even(N, 1));
      if (layout->num_functions() != N) {
        throw std::runtime_error(name + ": the layout must have N functions");
      }
      m_impl->size = N;
      m_impl->layout = std::move(layout);
      Impl* impl = m_impl.get();
      /* a device task, though it does no device work: TTG pushes data that is on a
       * device out to the host when it is sent to a host task */
      auto tt = ttg::make_tt<Space>([impl, name](const key_type& key, node_type&& node) -> TASKTYPE {
        impl->insert(key, std::move(node), name);
#ifndef MRA_ENABLE_HOST
        co_return;
#endif // MRA_ENABLE_HOST
      }, ttg::edges(in), ttg::edges(), name, {"input"}, {});
      tt->set_defer_writer(true);
      if constexpr (!std::is_same_v<ProcMap, ttg::Void>) tt->set_keymap(procmap);
      if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) tt->set_devicemap(devicemap);
      return tt;
    }

    /**
     * Feed the stored nodes, of all groups, into `out` once `control` fires at the
     * root key of group 0 (as make_start sends it; the roots of other groups are
     * ignored, so the vector does not depend on the groups of the graph's start).
     * Without `keep`, the nodes are taken out of the vector now, while the graph is
     * built. With `keep`, they are put back after all consumers of `out` are done
     * with them, so the vector is unchanged.
     */
    template <typename ProcMap = ttg::Void, typename DeviceMap = ttg::Void>
    auto make_feed(ttg::Edge<key_type, void>& control,
                   ttg::Edge<key_type, node_type>& out,
                   bool keep,
                   const std::string& name = "feed",
                   ProcMap procmap = {},
                   DeviceMap devicemap = {}) {
      /* the nodes this process sends, taken out of the vector now */
      struct Source {
        map_type nodes;
        std::set<key_type> keys;   // of the nodes this process holds, kept after they are sent
        std::mutex mtx;
      };
      auto source = std::make_shared<Source>();
      source->nodes = std::move(m_impl->nodes);
      m_impl->nodes.clear();
      for (const auto& [key, node] : source->nodes) source->keys.insert(key);

      ttg::Edge<int, void> source_e(name + "-source");
      ttg::Edge<key_type, node_type> forward_e(name + "-forward");

      /* every process sends its own nodes, of all groups: one source task per process */
      auto dispatch_tt = ttg::make_tt([](const key_type& key) {
        if (key.group() != 0) return;
        const int nproc = ttg::default_execution_context().size();
        for (int p = 0; p < nproc; ++p) ttg::sendk<0>(p);
      }, ttg::edges(control), ttg::edges(source_e), name + "-dispatch", {"control"}, {"source"});

      auto source_tt = ttg::make_tt([source](const int& pe) {
        std::lock_guard<std::mutex> lock(source->mtx);
        for (auto& [key, node] : source->nodes) ttg::send<0>(key, std::move(node));
        source->nodes.clear();
      }, ttg::edges(source_e), ttg::edges(forward_e), name, {"source"}, {"output"});
      source_tt->set_keymap([](const int& pe) { return pe; });

      /* A node the source sends becomes a new, mutable TTG datum, which TTG cannot
       * share with read-only consumers without copying it. Moving it on from the
       * task that took it over marks it read-only, after which TTG shares it among
       * all consumers of `out` (and defers a single consumer that takes it over).
       * The forward task runs on the process that holds the node (see its keymap):
       * the source is a host task, and a host task sends the host copy of a datum to
       * another process, while the data of a stored node is on the device. The
       * forward task is a device task, so TTG pushes the node out to the host before
       * sending it to a consumer on another process (with an MPI that cannot send
       * from device memory). */
      auto forward_tt = ttg::make_tt<Space>([](const key_type& key, node_type&& node) -> TASKTYPE {
#ifndef MRA_ENABLE_HOST
        co_await ttg::device::send<0>(key, std::move(node));
#else  // MRA_ENABLE_HOST
        ttg::send<0>(key, std::move(node));
#endif // MRA_ENABLE_HOST
      }, ttg::edges(forward_e), ttg::edges(out), name + "-forward", {"input"}, {"output"});
      /* the process holding a node: only the source's own process sends it, so the
       * keymap is only evaluated there for the keys it holds */
      const int this_rank = ttg::default_execution_context().rank();
      if constexpr (!std::is_same_v<ProcMap, ttg::Void>) {
        forward_tt->set_keymap([source, this_rank, procmap](const key_type& key) {
          return source->keys.count(key) ? this_rank : procmap(key);
        });
      } else {
        forward_tt->set_keymap([source, this_rank](const key_type& key) {
          return source->keys.count(key) ? this_rank : 0;
        });
      }
      if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) forward_tt->set_devicemap(devicemap);

      auto ins = std::make_tuple(dispatch_tt->template in<0>());
      auto outs = std::make_tuple(forward_tt->template out<0>());
      std::vector<std::unique_ptr<ttg::TTBase>> ops;
      ops.push_back(std::move(dispatch_tt));
      ops.push_back(std::move(source_tt));
      ops.push_back(std::move(forward_tt));
      if (keep) {
        Impl* impl = m_impl.get();
        /* a device task, as the store */
        auto restore_tt = ttg::make_tt<Space>([impl, name](const key_type& key, node_type&& node) -> TASKTYPE {
          impl->insert(key, std::move(node), name + "-restore");
#ifndef MRA_ENABLE_HOST
          co_return;
#endif // MRA_ENABLE_HOST
        }, ttg::edges(out), ttg::edges(), name + "-restore", {"input"}, {});
        restore_tt->set_defer_writer(true);
        if constexpr (!std::is_same_v<ProcMap, ttg::Void>) restore_tt->set_keymap(procmap);
        if constexpr (!std::is_same_v<DeviceMap, ttg::Void>) restore_tt->set_devicemap(devicemap);
        ops.push_back(std::move(restore_tt));
      }
      return make_ttg(std::move(ops), ins, outs, name);
    }
  };

} // namespace mra

#endif // MRA_TASKS_FUNCTIONVECTOR_H
