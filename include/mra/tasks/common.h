#ifndef MRA_TASKS_COMMON_H
#define MRA_TASKS_COMMON_H

#include <ttg.h>
#include "mra/kernels.h"
#include "mra/misc/key.h"
#include "mra/misc/types.h"
#include "mra/misc/domain.h"
#include "mra/misc/options.h"
#include "mra/misc/functiondata.h"
#include "mra/tensor/tensor.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/functionnode.h"
#include "mra/functors/gaussian.h"
#include "mra/functors/functionfunctor.h"

#include <ttg/serialization/backends.h>
#include <ttg/serialization/std/array.h>
#include <ttg/serialization/std/vector.h>

namespace mra{

  /**
   * Plain host-only container for make_compress's optional in-line
   * truncation support: for a node already emitted, whether each function's
   * wavelet coefficients survived (1) or were dropped/never present (0).
   * Deliberately NOT a Tensor/ttg::Buffer -- this value is only ever read or
   * written on the host (see mra/tasks/compress.h's do_compress, which packs
   * every child's KeptInfo into a single device buffer itself rather than
   * shipping each one to the device on its own), so there is no need to pay
   * for ttg::pinned_allocator_t's pinned-memory allocation or for
   * ttg::Buffer's device-residency bookkeeping -- a plain std::vector keeps
   * this off the device entirely, including when a `kept` value is sent to a
   * task running on a different process. Modeled on ChildLeafInfo in
   * mra/tensor/functionnode.h, which does the same for per-(function,child)
   * leaf bits. Empty means "nothing here" (a true leaf), same placeholder
   * meaning the old DenseTensor<T,1>-based version used.
   */
  template<typename T>
  struct KeptInfo : public ttg::TTValue<KeptInfo<T>> {
  private:
    std::vector<T> m_kept; // size N, or empty for "nothing here"

  public:
    KeptInfo() = default;
    KeptInfo(const KeptInfo&) = delete;
    KeptInfo& operator=(const KeptInfo&) = delete;
    KeptInfo(KeptInfo&&) = default;
    KeptInfo& operator=(KeptInfo&&) = default;

    explicit KeptInfo(size_type N) : m_kept(N, T(0)) { }

    bool empty() const { return m_kept.empty(); }
    size_type size() const { return static_cast<size_type>(m_kept.size()); }

    T& operator[](size_type i) { return m_kept[i]; }
    T operator[](size_type i) const { return m_kept[i]; }

    template <typename Archive>
    void serialize(Archive& ar) { ar & m_kept; }

    template <typename Archive>
    void serialize(Archive& ar, const unsigned int) { serialize(ar); }
  };

  /**
   * Make a start task that sends the keys of the batches to be projected
   * to the control edge.
   * This should be invoked only by Process 0 after the `ttg::execute()` was called
   * and will take care of all batches in the FunctionSet.
   *
   * Example:
   *
   * ```
   *   auto gaussians = ttg::make_functionset<Gaussian<T, NDIM>, NDIM>(pmap.group_manager());
   *   auto start = make_start(gaussians, project_control);
   *   ttg::execute();
   *   if (ttg::default_execution_context().rank() == 0) {
   *     start->invoke();
   *   }
   * ```
   */
  template <mra::Dimension NDIM, typename Functions>
  auto make_start(std::shared_ptr<Functions>& functions,
                  ttg::Edge<mra::Key<NDIM>, void>& ctl) {
    auto func = [functions]() {
      for (FunctionGroup group = 0; group < functions->num_groups(); ++group) {
        ttg::sendk<0>(mra::Key<NDIM>(group, 0));
      }
    };
    return ttg::make_tt<void>(func, ttg::edges(), edges(ctl), "start", {}, {"control"});
  }

  template <typename keyT, typename valueT>
  auto make_printer(const ttg::Edge<keyT, valueT>& in, const char* str = "", const bool doprint=true) {
    auto func = [str,doprint](const keyT& key, const valueT& value) -> TASKTYPE {
      if (doprint) {
        static std::mutex printer_guard;
#ifndef MRA_ENABLE_HOST
        /* pull the data back to the host */
        co_await ttg::device::select(value.coeffs().buffer());
        co_await ttg::device::wait(value.coeffs().buffer());
#endif // MRA_ENABLE_HOST

        // sanity check
        assert(value.coeffs().buffer().is_current_on(ttg::device::Device()));
        std::lock_guard<std::mutex> obolus(printer_guard);
        std::cout << str << " (" << key << "," << value << ")" << std::endl;
      }
    };
    auto tt = ttg::make_tt<Space>(func, ttg::edges(in), ttg::edges(), "printer", {"input"});

    // always execute on the rank that asks
    tt->set_keymap([&](const keyT&){ return ttg::default_execution_context().rank(); });
    return tt;
  }

  /* forward a reconstructed function node to the right input of do_compress
  * this is a device task to prevent data from being pulled back to the host
  * even though it will not actually perform any computation */
  template<typename T, mra::Dimension NDIM>
  static TASKTYPE do_send_leafs_up(const mra::Key<NDIM>& key, const mra::FunctionsReconstructedNode<T, NDIM>& node) {
    /* drop all inputs from nodes that are not leafs, they will be upstreamed by compress */
    if (!node.any_have_children()) {
#ifndef MRA_ENABLE_HOST
    co_await select_send_up(key, node, std::make_index_sequence<mra::Key<NDIM>::num_children()>{}, "do_send_leafs_up");
#else
    select_send_up(key, node, std::make_index_sequence<mra::Key<NDIM>::num_children()>{}, "do_send_leafs_up");
#endif
    }
  }

  /**
   * Companion to do_send_leafs_up used by make_compress's optional in-line
   * truncation support: forwards an empty "kept" placeholder up for the same
   * leaf nodes do_send_leafs_up forwards `p` for. A true tree leaf has no
   * wavelet coefficients of its own, so there is nothing to have "kept" --
   * an empty KeptInfo is the same "nothing here" placeholder make_truncate's
   * own dispatch_fn synthesizes for structurally-absent children (see
   * tasks/truncate.h).
   */
  template<typename T, mra::Dimension NDIM>
  static TASKTYPE do_send_leafs_kept_up(const mra::Key<NDIM>& key, const mra::FunctionsReconstructedNode<T, NDIM>& node) {
    if (!node.any_have_children()) {
      mra::KeptInfo<T> kept; // empty placeholder
#ifndef MRA_ENABLE_HOST
      co_await select_send_up(key, std::move(kept), std::make_index_sequence<mra::Key<NDIM>::num_children()>{}, "do_send_leafs_kept_up");
#else
      select_send_up(key, std::move(kept), std::make_index_sequence<mra::Key<NDIM>::num_children()>{}, "do_send_leafs_kept_up");
#endif
    }
  }

  /**
   * `Base` shifts which output terminal this ends up sending to (terminal
   * `Base + childindex()`), so a task with several same-shaped "send up to
   * parent" terminal groups (e.g. compress's optional `p` and `kept` groups)
   * can reuse this same helper for each group instead of hand-writing the
   * childindex dispatch per group. Defaulted to 0 so existing call sites are
   * unaffected.
   */
  template<std::size_t Base = 0, mra::Dimension NDIM, typename Value, std::size_t I, std::size_t... Is>
  static auto select_send_up(const mra::Key<NDIM>& key, Value&& value,
                            std::index_sequence<I, Is...>, const char *name = "select_send_up") {
    if (key.childindex() == I) {
      //std::cout << name << "-select_send_up " << key << " sending to " << key.parent() << " on " << (Base+I) << std::endl;
#ifndef MRA_ENABLE_HOST
      return ttg::device::send<Base + I>(key.parent(), std::forward<Value>(value));
#else
      return ttg::send<Base + I>(key.parent(), std::forward<Value>(value));
#endif
    } else if constexpr (sizeof...(Is) > 0){
      return select_send_up<Base>(key, std::forward<Value>(value), std::index_sequence<Is...>{}, name);
    }
    /* if we get here we messed up */
    throw std::runtime_error("Mismatching number of children!");
  }

} // namespace mra

#endif // MRA_TASKS_COMMON_H
