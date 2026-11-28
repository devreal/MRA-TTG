#ifndef MRA_TENSOR_SPARSITY_H
#define MRA_TENSOR_SPARSITY_H

#include <cstdint>
#include <cstring>
#include <algorithm>
#include <utility>
#include <vector>
#include "mra/misc/types.h"
#include "mra/tensor/dimensions.h"

namespace mra {


  namespace detail {

    template<typename T>
    SCOPE std::size_t align_to_type(std::size_t size) {
      //std::size_t mask = alignof(T) - 1;
      std::size_t mask = std::max(alignof(T), static_cast<size_t>(MRA_BUFFER_ALIGNMENT)) - 1;
      return size + (-size & mask);
    }



    enum class SparsityState : std::uint8_t { NONZERO = 1, ALLOCATED = 2, NONZERO_ALLOCATED = 3, SPARSE = 0 };

    SCOPE bool operator&(SparsityState a, SparsityState b) {
      return (static_cast<std::uint8_t>(a) & static_cast<std::uint8_t>(b)) != 0;
    }

    SCOPE bool operator|(SparsityState a, SparsityState b) {
      return (static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b)) != 0;
    }

    SCOPE SparsityState& operator|=(SparsityState& a, SparsityState b) {
      a = static_cast<SparsityState>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
      return a;
    }

    SCOPE SparsityState& operator&=(SparsityState& a, SparsityState b) {
      a = static_cast<SparsityState>(static_cast<std::uint8_t>(a) & static_cast<std::uint8_t>(b));
      return a;
    }

    /**
     * TODO: is that actually a good idea?
     */
    SCOPE SparsityState operator~(SparsityState a) {
      return static_cast<SparsityState>(~static_cast<std::uint8_t>(a));
    }

    /**
     * Converts a sparsity object (anything exposing is_nonzero()/is_allocated(),
     * e.g. RangeSparsityBase or SparsityInfo) into the SparseArrayBase inline
     * bitfield byte encoding, written directly into an arbitrary destination.
     * Used to avoid detouring through a MockTensor when the destination buffer
     * is already known (the tensor's own host buffer, or a pooled staging
     * buffer aggregating a whole device-kernel-launch batch).
     *
     * Sparsity types providing their own to_bytes() (e.g. RangeSparsityBase,
     * whose is_nonzero()/is_allocated() are linear scans over its ranges,
     * making the generic per-index loop quadratic) are dispatched to it.
     */
    template<typename SparsityT>
    void sparsity_to_bytes(const SparsityT& s, SparsityState* dest, size_type n) {
      if constexpr (requires { s.to_bytes(dest, n); }) {
        s.to_bytes(dest, n);
      } else {
        for (size_type i = 0; i < n; ++i) {
          dest[i] = s.is_nonzero(i) ? SparsityState::NONZERO_ALLOCATED
                  : s.is_allocated(i) ? SparsityState::ALLOCATED
                  : SparsityState::SPARSE;
        }
      }
    }


    /**
     * Like sparsity_to_bytes, but writes only the entries of dest that differ.
     * dest may be read concurrently, e.g., the host buffer of a tensor that several
     * tasks read (Tensor::current_view() refreshes it even on const tensors): an
     * entry is never transiently overwritten, and a destination that is already
     * up to date is not written at all.
     */
    template<typename SparsityT>
    void sparsity_update_bytes(const SparsityT& s, SparsityState* dest, size_type n) {
      thread_local std::vector<SparsityState> scratch;
      scratch.resize(n);
      sparsity_to_bytes(s, scratch.data(), n);
      for (size_type i = 0; i < n; ++i) {
        if (dest[i] != scratch[i]) dest[i] = scratch[i];
      }
    }

    template<typename ViewT, typename PredT>
    SCOPE size_type find_nth_pred(size_type N, size_type pos,
                                  const ViewT& view, PredT&& pred) {
      size_type count = 0;
      for (size_type i = 0; i < N; ++i) {
        if (pred(view, i)) {
          if (count == pos) {
            return i;
          }
          ++count;
        }
      }
      assert(false && "find_nth_nonzero: pos out of range for the number of non-zero entries in view");
      return N;
    }

    /**
     * Finds the function id of the `pos`-th non-zero entry in `view`'s
     * sparsity (0-indexed among non-zero entries), by a linear scan over
     * [0, N) of the view's own (already device-resident) inline sparsity
     * bitfield -- no separate host-built index list/transfer needed.
     * Device-callable; intended to be called ONCE per thread-block (e.g. by
     * the team lead during per-block setup, with the result shared via a
     * SHARED variable) rather than redundantly by every thread.
     * TODO: this is an O(N) scan per call; if it becomes a bottleneck, speed
     * it up by caching a running non-zero count (or a richer skip-ahead
     * structure) in the sparsity bitfield itself so this doesn't need a full
     * linear scan from 0 every time.
     */
    template<typename ViewT>
    SCOPE size_type find_nth_nonzero(size_type N, size_type pos, const ViewT& view) {
      return find_nth_pred(N, pos, view, [](const ViewT& v, size_type i) { return v.is_nonzero(i); });
    }

    template<typename ViewT>
    SCOPE size_type find_nth_allocated(size_type N, size_type pos, const ViewT& view) {
      return find_nth_pred(N, pos, view, [](const ViewT& v, size_type i) { return v.is_allocated(i); });
    }

#if defined(HAVE_DEVICE_ARCH)
    /**
     * Helpers for the warp-cooperative scans below (find_nth_*_warp): one
     * step tests one entry per lane of the calling warp, whose lanes beyond
     * the block size need not exist.
     */
    struct ScanWarp {
#if defined(__CUDA_ARCH__)
      using bits_type = unsigned;
#else
      using bits_type = unsigned long long;
#endif
      unsigned lane;
      unsigned nlanes;  // existing lanes of the warp

      DEVSCOPE ScanWarp() {
        lane = thread_id() % MRA_WARP_SIZE;
        const unsigned warp_base = thread_id() - lane;
        nlanes = (block_size() - warp_base < MRA_WARP_SIZE) ? block_size() - warp_base : MRA_WARP_SIZE;
      }

      /* the lanes for which p is true */
      DEVSCOPE bits_type ballot(bool p) const {
#if defined(__CUDA_ARCH__)
        return __ballot_sync((nlanes >= 32) ? 0xffffffffu : ((1u << nlanes) - 1), p);
#else
        return __ballot(p);
#endif
      }

      DEVSCOPE static size_type popc(bits_type bits) {
#if defined(__CUDA_ARCH__)
        return __popc(bits);
#else
        return __popcll(bits);
#endif
      }

      /* the lane of the k'th (0-indexed) set bit of bits */
      DEVSCOPE static size_type nth_set_bit(bits_type bits, size_type k) {
        for (; k > 0; --k) bits &= bits - 1;
#if defined(__CUDA_ARCH__)
        return __ffs(bits) - 1;
#else
        return __ffsll(bits) - 1;
#endif
      }
    };
#endif // HAVE_DEVICE_ARCH

    /**
     * Same as find_nth_pred, but computed cooperatively by the calling warp,
     * testing one entry per lane per step (O(N/warp size) steps instead of
     * O(N)): all existing lanes of the warp must call it, and all of them get
     * the result. Intended for the first warp of a block, whose lanes beyond
     * the block size need not exist. Serial on the host.
     */
    template<typename ViewT, typename PredT>
    SCOPE size_type find_nth_pred_warp(size_type N, size_type pos,
                                       const ViewT& view, PredT&& pred) {
#if defined(HAVE_DEVICE_ARCH)
      const ScanWarp sw;
      size_type count = 0;
      for (size_type base = 0; base < N; base += sw.nlanes) {
        const size_type i = base + sw.lane;
        const auto bits = sw.ballot((i < N) && pred(view, i));
        const size_type c = ScanWarp::popc(bits);
        if (pos < count + c) {
          return base + ScanWarp::nth_set_bit(bits, pos - count);
        }
        count += c;
      }
      assert(false && "find_nth_pred_warp: pos out of range for the number of matching entries in view");
      return N;
#else  // HAVE_DEVICE_ARCH
      return find_nth_pred(N, pos, view, std::forward<PredT>(pred));
#endif // HAVE_DEVICE_ARCH
    }

    /** Warp-cooperative find_nth_nonzero, see find_nth_pred_warp. */
    template<typename ViewT>
    SCOPE size_type find_nth_nonzero_warp(size_type N, size_type pos, const ViewT& view) {
      return find_nth_pred_warp(N, pos, view, [](const ViewT& v, size_type i) { return v.is_nonzero(i); });
    }

    /** Warp-cooperative find_nth_allocated, see find_nth_pred_warp. */
    template<typename ViewT>
    SCOPE size_type find_nth_allocated_warp(size_type N, size_type pos, const ViewT& view) {
      return find_nth_pred_warp(N, pos, view, [](const ViewT& v, size_type i) { return v.is_allocated(i); });
    }

    /**
     * Same as find_nth_nonzero, but for kernels whose skip condition ORs two
     * (or more) genuinely independent views' sparsity -- e.g. reconstruct's
     * node/from_parent, where neither view's own sparsity provably subsumes
     * the other's (unlike compress's p/result, where a single-view scan
     * suffices). Finds the function id of the `pos`-th entry that is
     * non-zero in ANY of `view`/`more...`, by a linear scan over [0, N).
     * Device-callable; call ONCE per thread-block, same as find_nth_nonzero.
     */
    template<typename ViewT, typename... MoreViews>
    SCOPE size_type find_nth_nonzero_any(size_type N, size_type pos, const ViewT& view, const MoreViews&... more) {
      size_type count = 0;
      for (size_type i = 0; i < N; ++i) {
        // Deliberately NOT a `(more.is_nonzero(i) || ...)` fold expression:
        // with ~10 identically-typed MoreViews (reconstruct's
        // from_parent/result/r_arr[0..7]), that fold was observed to make
        // this function report zero non-zero entries in the union even
        // though every individual view's is_nonzero(i) checked out true
        // when read directly at the call site -- the same class of nvcc EDG
        // front-end confusion documented elsewhere in this codebase for
        // complex pack-expansion patterns (see e.g. muopxv_fast's comment in
        // mra/kernels/convolution.h). A plain comma-fold accumulating into a
        // local sidesteps whatever code path the `||`-fold takes.
        bool nz = view.is_nonzero(i);
        ((nz = nz || more.is_nonzero(i)), ...);
        if (nz) {
          if (count == pos) {
            return i;
          }
          ++count;
        }
      }
      assert(false && "find_nth_nonzero_any: pos out of range for the number of non-zero entries in the union");
      return N;
    }

    /**
     * Same as find_nth_nonzero_any(N, pos, node_view, from_parent_view), but
     * also unions in result_view and every element of r_arr (e.g.
     * reconstruct's result/r_arr[0..7], whose own sparsity criteria --
     * from_parent.is_leaf, "from_parent is Inner" per child -- are
     * independent of node/from_parent's *value* sparsity, so a scan that
     * only looked at node_view/from_parent_view could miss positions those
     * outputs still need visited). Takes r_arr's index sequence as an
     * explicit trailing parameter (rather than unpacking it via a nested
     * index-sequence lambda at the call site) to avoid an nvcc EDG
     * front-end bug where a lambda's own template parameter pack loses
     * track of an enclosing function's compiler-synthesized
     * abbreviated-auto template parameters -- see e.g. muopxv_fast's
     * comment in mra/kernels/convolution.h for the same class of issue.
     */
    template<typename NodeViewT, typename FPViewT, typename ResultViewT, typename ArrT, std::size_t... Is>
#if defined(__CUDA_ARCH__)
    __forceinline__
#endif
    SCOPE size_type find_nth_nonzero_any_with_result(size_type N, size_type pos,
                                                      const NodeViewT& node_view, const FPViewT& from_parent_view,
                                                      const ResultViewT& result_view, const ArrT& r_arr,
                                                      std::index_sequence<Is...>) {
      return find_nth_nonzero_any(N, pos, node_view, from_parent_view, result_view, r_arr[Is]...);
    }

    /**
     * Warp-cooperative find_nth_nonzero_any, see find_nth_pred_warp for the
     * calling convention. Written out rather than as find_nth_pred_warp with
     * a predicate over the views pack, and with the same comma-fold as
     * find_nth_nonzero_any, to steer clear of the nvcc pack-expansion issues
     * described there.
     */
    template<typename ViewT, typename... MoreViews>
    SCOPE size_type find_nth_nonzero_any_warp(size_type N, size_type pos, const ViewT& view, const MoreViews&... more) {
#if defined(HAVE_DEVICE_ARCH)
      const ScanWarp sw;
      size_type count = 0;
      for (size_type base = 0; base < N; base += sw.nlanes) {
        const size_type i = base + sw.lane;
        bool nz = false;
        if (i < N) {
          nz = view.is_nonzero(i);
          ((nz = nz || more.is_nonzero(i)), ...);
        }
        const auto bits = sw.ballot(nz);
        const size_type c = ScanWarp::popc(bits);
        if (pos < count + c) {
          return base + ScanWarp::nth_set_bit(bits, pos - count);
        }
        count += c;
      }
      assert(false && "find_nth_nonzero_any_warp: pos out of range for the number of non-zero entries in the views");
      return N;
#else  // HAVE_DEVICE_ARCH
      return find_nth_nonzero_any(N, pos, view, more...);
#endif // HAVE_DEVICE_ARCH
    }

    /** Warp-cooperative find_nth_nonzero_any_with_result, see find_nth_nonzero_any_warp. */
    template<typename NodeViewT, typename FPViewT, typename ResultViewT, typename ArrT, std::size_t... Is>
#if defined(__CUDA_ARCH__)
    __forceinline__
#endif
    SCOPE size_type find_nth_nonzero_any_with_result_warp(size_type N, size_type pos,
                                                           const NodeViewT& node_view, const FPViewT& from_parent_view,
                                                           const ResultViewT& result_view, const ArrT& r_arr,
                                                           std::index_sequence<Is...>) {
      return find_nth_nonzero_any_warp(N, pos, node_view, from_parent_view, result_view, r_arr[Is]...);
    }

    /**
     * Debug-only counterpart to find_nth_nonzero_any: counts how many of
     * [0, N) are non-zero in ANY of `view`/`more...`, by the same linear
     * scan over the views' own (already device-resident) inline sparsity
     * bitfields. Used to cross-check a host-computed union non-zero count
     * (e.g. reconstruct's work_sparsity, built from a separate SparsityInfo
     * union over the *host*-side RangeSparsityBase sparsity) against what
     * the device bitfields these views actually carry agree on -- the two
     * are maintained independently (nothing scatters the host union result
     * into these views' bitfields), so a mismatch here means the launch
     * grid was sized wrong: too few blocks silently drops real work, too
     * many makes find_nth_nonzero_any run past the real count. Not meant
     * for the hot path -- gate call sites behind MRA_CHECK_NORMS.
     *
     * Named distinctly from mra::count_nonzero_any (sparsityinfo.h, a
     * single-tensor host-side wrapper around Tensor::sparsity().count()) to
     * avoid any confusion between the two -- different namespace, different
     * arity, but similar enough names to trip someone up otherwise.
     */
    template<typename ViewT, typename... MoreViews>
    SCOPE size_type count_union_nonzero(size_type N, const ViewT& view, const MoreViews&... more) {
      size_type count = 0;
      for (size_type i = 0; i < N; ++i) {
        if (view.is_nonzero(i) || (more.is_nonzero(i) || ...)) {
          ++count;
        }
      }
      return count;
    }

    /**
     * Same as count_union_nonzero(N, node_view, from_parent_view), but also
     * unions in result_view and every element of r_arr -- see
     * find_nth_nonzero_any_with_result's comment for why r_arr's index
     * sequence is a trailing parameter here rather than a nested lambda at
     * the call site.
     */
    template<typename NodeViewT, typename FPViewT, typename ResultViewT, typename ArrT, std::size_t... Is>
    SCOPE size_type count_union_nonzero_with_result(size_type N,
                                                     const NodeViewT& node_view, const FPViewT& from_parent_view,
                                                     const ResultViewT& result_view, const ArrT& r_arr,
                                                     std::index_sequence<Is...>) {
      return count_union_nonzero(N, node_view, from_parent_view, result_view, r_arr[Is]...);
    }

    /**
     * Debug-only: verifies that `subset`'s non-zero set is fully contained
     * in the union of `unionView`/`more...`'s non-zero sets -- i.e. that
     * every position `subset` needs data at is a position the launch grid
     * (sized by that union's coverage) actually visits. Returns the first
     * index where this is violated (subset non-zero but none of
     * unionView/more... non-zero), or N if no violation is found. `more`
     * may be empty, for the single-view-superset case (e.g. compress's
     * result vs. p).
     *
     * Motivating case: reconstruct's `result`/`r_arr[c]` sparsity is built
     * from a *different* criterion (from_parent.is_leaf) than the grid's own
     * coverage (union of node/from_parent *value* sparsity) -- the two are
     * only equivalent if a separate, indirect invariant holds elsewhere in
     * the code (a leaf position's from_parent value is always non-zero).
     * count_union_nonzero matching only proves the grid's own two inputs
     * agree on their total count; it says nothing about whether a third,
     * differently-sourced sparsity like `result`'s stays inside that set.
     */
    template<typename SubsetViewT, typename ViewT, typename... MoreViews>
    SCOPE size_type find_nonzero_not_in_union(size_type N, const SubsetViewT& subset,
                                               const ViewT& unionView, const MoreViews&... more) {
      for (size_type i = 0; i < N; ++i) {
        if (subset.is_nonzero(i) && !(unionView.is_nonzero(i) || (more.is_nonzero(i) || ...))) {
          return i;
        }
      }
      return N;
    }

  } // namespace detail

  /**
   * Traits for sparsity information of a tensor.
   */
  template<typename T>
  struct sparsity_traits {};

  /**
   * View for sparsity information of a tensor where the first dimension is sparse.
   * A TensorView can derive from this class to manage sparsity information contained
   * in the memory of the Tensor. This is useful for on-device representations of sparse tensors
   * and for transferring sparsity information between hosts.
   *
   * The derived class must implement:
   *  std::size_t dim(Dimension d) const; // returns the size of dimension d
   *  std::size_t ndim() const; // returns the number of dimensions
   *  std::array<std::size_t, N> dims() const; // returns sizes of all dimensions
   *  ValueType* storage(); // returns pointer to the beginning of the allocated storage
   *  const ValueType* storage() const; // returns pointer to the beginning of the allocated storage
   */
  template<typename Derived, typename ValueType>
  struct SparseArrayBase {

    using value_type = ValueType;
    using sparsity_type = SparseArrayBase<Derived, value_type>;

  private:

    using unit_type = detail::SparsityState;


    SCOPE void* storage() {
      return static_cast<Derived*>(this)->storage();
    }

    SCOPE const void* storage() const {
      return static_cast<const Derived*>(this)->storage();
    }

    SCOPE unit_type* sparsity_data() {
      return static_cast<unit_type*>(storage());
    }

    SCOPE const unit_type* sparsity_data() const {
      return static_cast<const unit_type*>(storage());
    }

    /**
     * Returns the number of value_type entries needed to store the sparsity data.
     */
    SCOPE std::size_t value_count() const {
      return detail::align_to_type<value_type>(count()) / sizeof(value_type);
    }


  public:


    class sparsity_iterator {
      const unit_type* m_start = nullptr;
      const unit_type* m_pos   = nullptr;
      detail::SparsityState m_type;

    public:
      sparsity_iterator(const unit_type* data, detail::SparsityState type)
      : m_start(data)
      , m_pos(data)
      , m_type(type)
      { }

      sparsity_iterator& operator++() {
        while (!(*(++m_pos) & m_type))
        { }
        return *this;
      }

      size_type operator*() const {
        return (m_pos - m_start); // return the index
      }

      bool operator!=(const sparsity_iterator& other) const {
        return m_pos != other.m_pos;
      }
    }; // class sparsity_iterator


    SparseArrayBase() = default;

    /**
     * Returns the size of the sparse dimension (dimension 0).
     */
    SCOPE std::size_t count() const {
      return static_cast<const Derived*>(this)->dim(0);
    }

    /**
     * Returns the offset to the data portion of the tensor.
     */
    SCOPE std::size_t data_offset() const {
      return detail::align_to_type<value_type>(count());
    }

    /**
     * Returns pointer to the data portion of the tensor.
     */
    SCOPE value_type* data() {
      return static_cast<value_type*>(storage()) + value_count();
    }

    /**
     * Returns pointer to the data portion of the tensor.
     */
    SCOPE const value_type* data() const {
      return static_cast<const value_type*>(storage()) + value_count();
    }

    /**
     * Returns true if the i'th element in the sparse dimension is non-zero.
     */
    /**
     * Returns true if the i'th element in the sparse dimension is non-zero.
     * Safe with null storage (returns false), consistent with is_zero().
     */
    SCOPE bool is_nonzero(std::size_t i) const {
      auto sd = sparsity_data();
      if (nullptr == sd) {
        return false;
      }
      const unit_type byte = sd[i];
      return byte & static_cast<unit_type>(detail::SparsityState::NONZERO);
    }

    SCOPE bool is_zero(std::size_t i) const {
      auto sd = sparsity_data();
      if (nullptr == sd) {
        return true; // if no sparsity data, treat as all zero
      }
      const unit_type byte = sd[i];
      return (byte & static_cast<unit_type>(detail::SparsityState::NONZERO)) == 0;
    }

    SCOPE bool is_any_nonzero() const {
      const std::size_t n = count();
      for (std::size_t i = 0; i < n; ++i) {
        if (is_nonzero(i)) {
          return true;
        }
      }
      return false;
    }

    SCOPE bool is_all_zero() const {
      const std::size_t n = count();
      for (std::size_t i = 0; i < n; ++i) {
        if (!is_zero(i)) {
          return false;
        }
      }
      return true;
    }

    /**
     * Sets the i'th entry in the sparse dimension to non-zero and allocated.
     */
    SCOPE void set_nonzero(std::size_t i) {
      unit_type& byte = sparsity_data()[i];
      byte = static_cast<unit_type>(detail::SparsityState::NONZERO_ALLOCATED);
    }

    /**
     * Sets the i'th entry in the sparse dimension to zero.
     */
    SCOPE void set_zero(std::size_t i) {
      unit_type& byte = sparsity_data()[i];
      byte &= static_cast<unit_type>(detail::SparsityState::ALLOCATED); // keep allocated bit but clear non-zero bit
    }

    SCOPE void set_nonzero_all() {
      const std::size_t n = count();
      for (std::size_t i = 0; i < n; ++i) {
        set_nonzero(i);
      }
    }

    SCOPE void set_zero_all() {
      const std::size_t n = count();
      for (std::size_t i = 0; i < n; ++i) {
        set_zero(i);
      }
    }

    /**
     * Mark the given id as unallocated and zero.
     */
    void remove(size_type id) {
      sparsity_data()[id] = detail::SparsityState::SPARSE;
    }

    void reset() {
      std::fill(static_cast<value_type*>(storage()), static_cast<value_type*>(storage()) + value_count(), value_type{});
    }

    SCOPE std::size_t count_nonzero() const {
      const std::size_t n = count();
      std::size_t count = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (is_nonzero(i)) {
          ++count;
        }
      }
      return count;
    }

    /**
     * Returns true if the i'th entry in the sparse dimension is allocated (non-zero or zero).
     */
    SCOPE bool is_allocated(std::size_t i) const {
      const unit_type byte = sparsity_data()[i];
      return byte & static_cast<unit_type>(detail::SparsityState::ALLOCATED);
    }

    SCOPE void set_allocated(std::size_t i) {
      unit_type& byte = sparsity_data()[i];
      byte = static_cast<unit_type>(detail::SparsityState::ALLOCATED);
    }

    SCOPE void set_deallocated(std::size_t i) {
      unit_type& byte = sparsity_data()[i];
      byte &= ~static_cast<unit_type>(detail::SparsityState::ALLOCATED);
    }

    /**
     * Directly writes the raw sparsity state at index i. Device-callable
     * (unlike apply_sparsity()/remove(), which are host-only); used to
     * scatter pre-aggregated sparsity bytes into this tensor's own inline
     * bitfield (e.g. from a batch-wide staging buffer).
     */
    SCOPE void set_state(std::size_t i, detail::SparsityState s) {
      sparsity_data()[i] = s;
    }

    SCOPE void set_deallocated_all() {
      const std::size_t n = static_cast<const Derived*>(this)->dim(0);
      for (std::size_t i = 0; i < n; ++i) {
        set_deallocated(i);
      }
    }

    SCOPE void set_allocated_all() {
      const std::size_t n = static_cast<const Derived*>(this)->dim(0);
      for (std::size_t i = 0; i < n; ++i) {
        set_allocated(i);
      }
    }

    SCOPE std::size_t count_allocated() const {
      const std::size_t n = static_cast<const Derived*>(this)->dim(0);
      std::size_t count = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (is_allocated(i)) {
          ++count;
        }
      }
      return count;
    }

  private:

    /* the number of values of one entry of the sparse dimension (the product of dimensions 1:NDIM-1) */
    SCOPE std::size_t entry_size() const {
      std::size_t data_size = static_cast<const Derived*>(this)->dim(1);
      auto dims = static_cast<const Derived*>(this)->dims();
      for (std::size_t d = 2; d < static_cast<const Derived*>(this)->ndim(); ++d) {
        data_size *= dims[d];
      }
      return data_size;
    }

    /* the ALLOCATED bit of each of the eight sparsity bytes of a word */
    static constexpr std::uint64_t allocated_bits = 0x0202020202020202ull;
    static_assert(static_cast<unsigned>(detail::SparsityState::ALLOCATED) == 0x02);

    /* whether the sparsity bytes can be read as 8-byte words: they start the storage, which is
     * aligned for value_type, and are padded to a multiple of sizeof(value_type) */
    static constexpr bool word_scan = alignof(value_type) >= 8 && sizeof(value_type) % 8 == 0;

    /* the k'th 8-byte word of the sparsity bytes */
    SCOPE std::uint64_t sparsity_word(std::size_t k) const {
#if defined(HAVE_DEVICE_ARCH) && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
      return reinterpret_cast<const std::uint64_t*>(sparsity_data())[k];
#else
      std::uint64_t w;
      std::memcpy(&w, reinterpret_cast<const unsigned char*>(sparsity_data()) + 8*k, 8);
      return w;
#endif
    }

    SCOPE static std::size_t popcount64(std::uint64_t w) {
#if defined(HAVE_DEVICE_ARCH) && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
      return __popcll(w);
#else
      return __builtin_popcountll(w);
#endif
    }

  public:

    /**
     * The number of allocated entries before the i'th entry of the sparse dimension.
     * Serial, eight entries per step where the sparsity bytes can be read as words.
     */
    SCOPE std::size_t count_allocated_before(std::size_t i) const {
      std::size_t n = 0, j = 0;
      if constexpr (word_scan) {
        for (; j + 8 <= i; j += 8) n += popcount64(sparsity_word(j/8) & allocated_bits);
      }
      for (; j < i; ++j) n += is_allocated(j) ? 1 : 0;
      return n;
    }

    /**
     * Returns the offset in the data portion corresponding to the i'th element.
     */
    SCOPE std::size_t offset_of(std::size_t i) const {
      return count_allocated_before(i) * entry_size();
    }

#if defined(HAVE_DEVICE_ARCH)
    /**
     * Same as offset_of, computed cooperatively by the calling warp (all existing lanes of it
     * must call it, all get the result; see find_nth_pred_warp): each lane counts one word of
     * eight sparsity bytes per step, so a step covers 256 entries instead of one.
     */
    DEVSCOPE std::size_t offset_of_warp(std::size_t i) const {
      if constexpr (!word_scan) {
        return offset_of(i);
      } else {
        const detail::ScanWarp sw;
        const std::size_t words = i / 8;
        std::size_t n = 0;
        for (std::size_t base = 0; base < words; base += sw.nlanes) {
          const std::size_t k = base + sw.lane;
          const unsigned c = (k < words) ? unsigned(popcount64(sparsity_word(k) & allocated_bits)) : 0u; // 0..8
          /* the sum of c over the lanes, one bit plane at a time */
          for (unsigned b = 0; b < 4; ++b) n += detail::ScanWarp::popc(sw.ballot((c >> b) & 1u)) << b;
        }
        for (std::size_t j = 8*words; j < i; ++j) n += is_allocated(j) ? 1 : 0; // the tail, by every lane
        return n * entry_size();
      }
    }
#endif // HAVE_DEVICE_ARCH


    void apply_sparsity(const SparseArrayBase& s) {
      assert(count() == s.count());
      std::memcpy(storage(), s.storage(), s.count());
    }

    template<typename SparsityT>
    void apply_sparsity(const SparsityT& s) {
      assert(count() == s.count());
      /* zero out first */
      reset();
      for (size_type i = 0; i < count(); ++i) {
        if (s.is_nonzero(i)) {
          set_nonzero(i);
        } else if (s.is_allocated(i)) {
          set_allocated(i);
        } else {
          remove(i);
        }
      }
    }

    /* form the union with the given SparseArrayBase */
    void union_sparsity(const SparseArrayBase& s) {
      assert(count() == s.count());
      for (size_type i = 0; i < count(); ++i) {
        if (s.is_nonzero(i)) {
          set_nonzero(i);
        }
      }
    }

    /* form the union with the given sparsity */
    template<typename SparsityT>
    void union_sparsity(const SparsityT& s) {
      assert(count() == s.count());
      for (auto iter = s.begin_nonzero(); iter != s.end_nonzero(); ++iter) {
        set_nonzero(*iter);
      }
    }

    /* form the intersection with the given sparsity array */
    void intersect_sparsity(const SparseArrayBase& s) {
      assert(count() == s.count());
      for (size_type i = 0; i < count(); ++i) {
        if (!s.is_nonzero(i)) {
          remove(i);
        }
      }
    }

    /* form the intersection with the given sparsity */
    template<typename SparsityT>
    void intersect_sparsity(const SparsityT& s) {
      assert(count() == s.count());
      size_type i = 0;
      for (auto iter = s.begin_nonzero(); iter != s.end_nonzero(); ++iter, ++i) {
        while (i < *iter) {
          remove(i++);
        }
      }
      while (i < count()) {
        remove(i++);
      }
    }

    using iterator = sparsity_iterator;

    iterator begin_nonzero() {
      return iterator(sparsity_data(), detail::SparsityState::NONZERO);
    }

    iterator end_nonzero() {
      return iterator(sparsity_data() + count(), detail::SparsityState::NONZERO);
    }

    iterator begin_allocated() {
      return iterator(sparsity_data(), detail::SparsityState::ALLOCATED);
    }

    iterator end_allocated() {
      return iterator(sparsity_data() + count(), detail::SparsityState::ALLOCATED);
    }
  };


  template<typename Derived, typename ValueType>
  struct sparsity_traits<SparseArrayBase<Derived, ValueType>> {
    using derived_type = Derived;
    using value_type = ValueType;
    template<typename T, typename U>
    using sparsity_type = SparseArrayBase<T, U>;
    static constexpr bool is_sparse() { return true; }
    /**
     * Whether the sparsity information is stored inline with the data.
     * If true, query the space_required() function to get the additional space needed.
     */
    static constexpr bool inline_storage() { return true; }
    /**
     * Whether the sparsity information allocates additional storage.
     */
    static constexpr bool allocates_storage() { return false; }
    /**
     * How much additional space (in units of \ref value_type) is required to store the sparsity information.
     */
    template<std::size_t NDIM>
    static size_type required_space(const std::array<size_type, NDIM>& dims) {
      // worst case: every entry is its own range
      return detail::align_to_type<value_type>(dims[0]) / sizeof(value_type);
    }

    template<size_type NDIM>
    static size_type required_space(const DynamicDimensions<NDIM>& dims) {
      // worst case: every entry is its own range
      return detail::align_to_type<value_type>(dims[0]) / sizeof(value_type);
    }

    static constexpr std::string name() {
      return "SparseArrayBase";
    }
  };


  namespace detail {

    struct Range {
      ssize_type from = -1; // inclusive
      ssize_type to   = -1; // inclusive

      Range() = default;

      Range(ssize_type i)
      : from(i)
      , to(i)
      { }

      Range(ssize_type from, ssize_type to)
      : from(from)
      , to(to)
      { }

      void append(ssize_type i) {
        if (from == -1) {
          from = i;
          to   = i;
        } else if (i == to + 1) {
          to = i;
        } else if (i == from - 1) {
          from = i;
        } else {
          throw std::invalid_argument("Cannot append non-contiguous index to range");
        }
      }

      bool is_contiguous(ssize_type i) const {
        return is_empty() || from-1 == i || to+1 == i;
      }

      bool is_empty() const {
        return from == -1 && to == -1;
      }

      bool contains(ssize_type i) const {
        return from <= i && i <= to;
      }

      template <typename Archive>
      void serialize(Archive &ar) {
        ar & from & to;
      }

      template <typename Archive>
      void serialize(Archive &ar, const unsigned int) {
        serialize(ar);
      }

    }; // class Range



    inline std::ostream& operator<<(std::ostream& os, const Range& r) {
      os << "[" << r.from << ", " << r.to << "]";
      return os;
    }


  } // namespace detail


  /**
   * Encoding of sparsity information using ranges.
   *
   * This encoding is more efficient than SparseArrayBase but is less flexible
   * with a higher cost for updates. Also does not support concurrent updates on the device.
   *
   * \tparam ValueT The type of the values used by the owning container.
   *                Sparsity will ensure proper alignment for this type but will
   *                repurpose the memory to the type needed to encode sparsity.
   */
  template<typename Derived, typename ValueT>
  struct RangeSparsityBase {
    using value_type = std::decay_t<ValueT>;
    using sparsity_type = RangeSparsityBase<Derived, value_type>;

  private:
    class sparsity_iterator {
      using iter_type = typename std::vector<detail::Range>::const_iterator;
      iter_type m_iter, m_end;
      size_type m_id = 0;

    public:
      sparsity_iterator(const iter_type& ranges_iter, const iter_type& ranges_end)
      : m_iter(ranges_iter)
      , m_end(ranges_end)
      {
        if (m_iter != m_end) {
          m_id = m_iter->from;
        }
      }

      sparsity_iterator& operator++() {
        if (m_iter->to == m_id) {
          ++m_iter;
          if (m_iter != m_end) {
            m_id = m_iter->from;
          }
        } else {
          ++m_id;
        }
        return *this;
      }

      bool operator==(const sparsity_iterator& other) const {
        return m_iter == other.m_iter && (m_iter == m_end || m_id == other.m_id);
      }

      bool operator!=(const sparsity_iterator& other) const {
        return !(*this == other);
      }

      size_type operator*() const {
        return m_id;
      }
    }; // class sparsity_iterator

    std::vector<detail::Range> m_non_zero_ranges;   // ranges of non-zero entries
    std::vector<detail::Range> m_allocated_ranges;  // ranges of allocated entries

    void add(size_type id, std::vector<detail::Range>& ranges) {
      for (auto it = ranges.begin(); it != ranges.end(); ++it) {
        if (it->contains(id)) {
          return;
        }
        if (it->is_contiguous(id)) {
          // extend existing range
          it->append(id);
          // check for possible merge with previous range first
          if (it != ranges.begin()) {
            auto prev = std::prev(it);
            if (prev->is_contiguous(it->from)) {
              // merge with previous range; it is now invalid, use prev
              prev->to = it->to;
              it = ranges.erase(it);  // it now points to element after the erased one
              it = prev;              // step back so the next-merge check uses the merged range
            }
          }
          // check for possible merge with next range
          auto next = std::next(it);
          if (next != ranges.end() && it->is_contiguous(next->from)) {
            // merge with next range
            it->to = next->to;
            ranges.erase(next);
          }
          return;
        }
        if (id < it->from) {
          // insert before the current range
          auto next = ++it;
          auto prev = --it;
          if (next != ranges.end() && next->from == id+1) {
            // append to front
            next->from = id;
          } else if (it != ranges.begin() && prev->to == id-1) {
            // append to back
            prev->to = id;
          } else {
            // insert new range
            ranges.insert(it, detail::Range(id));
          }
          return;
        }
      }
      // add to the end
      ranges.push_back(detail::Range(id));
    }

    void remove(size_type id, std::vector<detail::Range>& ranges) {
      for (auto it = ranges.begin(); it != ranges.end(); ++it) {
        if (it->contains(id)) {
          if (it->from == it->to) {
            /* remove entire range */
            ranges.erase(it);
          } else if (it->from == id) {
            /* remove from beginning of range */
            it->from++;
          } else if (it->to == id) {
            /* remove from end of range */
            it->to--;
          } else {
            /* split the range: save original end before modifying it */
            auto original_to = it->to;
            auto next = it + 1;
            it->to = id - 1;
            ranges.insert(next, detail::Range(id + 1, original_to));
          }
          return;
        }
      }
    }

    bool contains(size_type id, const std::vector<detail::Range>& ranges) const {
      assert(count() > 0 || ranges.empty());
      for (const auto& r : ranges) {
        if (r.contains(id)) {
          return true;
        }
      }
      return false;
    }

    // allow other base classes access
    template<typename, typename>
    friend struct RangeSparsityBase;

  public:

    constexpr RangeSparsityBase() = default;

    /* pointer is ignored, the sparsity information manages its own memory */
    template<typename T>
    RangeSparsityBase(T* ptr)
    { }

    /* copy construction allocates memory */
    RangeSparsityBase(const RangeSparsityBase&) = delete;

    /* move construction */
    RangeSparsityBase(RangeSparsityBase&& other) = default;

    RangeSparsityBase& operator=(RangeSparsityBase&& other) = default;

    RangeSparsityBase& operator=(const RangeSparsityBase& other) = delete;

    ~RangeSparsityBase() = default;


    /**
     * Returns the size of the sparse dimension (dimension 0).
     */
    SCOPE std::size_t count() const {
      return static_cast<const Derived*>(this)->dim(0);
    }

    /* returns true if value is not zero */
    bool is_nonzero(size_type id) const {
      return contains(id, m_non_zero_ranges);
    }

    bool is_zero(size_type id) const {
      return !contains(id, m_non_zero_ranges);
    }

    SCOPE bool is_any_nonzero() const {
      return !m_non_zero_ranges.empty();
    }

    SCOPE bool is_all_nonzero() const {
      return m_non_zero_ranges.size() == 1 && m_non_zero_ranges[0].from == 0 && m_non_zero_ranges[0].to == count() - 1;
    }

    /**
     * Returns true if the given id is allocated.
     */
    bool is_allocated(size_type id) const {
      return contains(id, m_allocated_ranges);
    }

    /**
     * The number of non-zero entries.
     */
    size_type count_nonzero() const {
      size_type res = 0;
      for (const auto& r : m_non_zero_ranges) {
        res += r.to - r.from + 1;
      }
      return res;
    }

    /**
     * The number of allocated entries (non-zero or zero).
     */
    size_type count_allocated() const {
      size_type res = 0;
      for (const auto& r : m_allocated_ranges) {
        res += r.to - r.from + 1;
      }
      return res;
    }

    /**
     * The offset of a given id, i.e., the sum of
     * all non-zero entries before the given id.
     */
    size_type offset(size_type id) const {
      size_type offset = 0;
      for (const auto& r : m_allocated_ranges) {
        if (r.to < id) {
          offset += r.to - r.from + 1;
        } else {
          return offset + id - r.from;
        }
      }
      return offset;
    }

    /**
     * Mark the given id as allocated and non-zero.
     */
    void set_nonzero(size_type id) {
      add(id, m_non_zero_ranges);
      // if it's nonzero it's also allocated
      add(id, m_allocated_ranges);
    }

    /**
     * Mark the given id as allocated only, if it was allocated before.
     * Otherwise the id is marked as unallocated and zero.
     */
    void set_allocated(size_type id) {
      add(id, m_allocated_ranges);
    }

    /* Mark all as zero */
    void set_all_zero() {
      m_non_zero_ranges.clear();
      m_allocated_ranges.clear();
    }

    /* Mark all as zero */
    void reset() {
      set_all_zero();
    }

    /**
     * Mark all ids as allocated and non-zeros
     */
    void set_all_nonzero() {
      m_non_zero_ranges.clear();
      m_non_zero_ranges.emplace_back(0, count() - 1);
      m_allocated_ranges.clear();
      m_allocated_ranges.emplace_back(0, count() - 1);
      assert(m_allocated_ranges.size() == 1);
    }

    /**
     * Mark all ids as allocated only.
     */
    void set_all_allocated() {
      m_allocated_ranges.clear();
      m_allocated_ranges.emplace_back(0, count() - 1);
      assert(m_allocated_ranges.size() == 1);
    }

    /**
     * Mark the given id as and zero. It will still be marked as allocated.
     */
    void set_zero(size_type id) {
      remove(id, m_non_zero_ranges);
    }

    /**
     * Remove the id from the sparsity information.
     * Marks it both zero and not allocated.
     */
    void remove(size_type id) {
      remove(id, m_non_zero_ranges);
      remove(id, m_allocated_ranges);
    }

    /* apply sparsity information from input
     * the count must be the same on both sparsity objects
     * and both sparsity objects must point to the same memory space */
    template<typename Derived_, typename Value_>
    void apply_sparsity(const SparseArrayBase<Derived_, Value_>& s) {
      m_non_zero_ranges.clear();
      m_allocated_ranges.clear();
      detail::Range ra  = {-1, -1}; // range for allocated entries
      detail::Range rnz = {-1, -1}; // range for nonzero entries
      auto add_to_range = [&](size_type i, detail::Range& r, std::vector<detail::Range>& ranges) {
        if (r.is_contiguous(i)) {
          r.append(i);
        } else {
          if (!r.is_empty()) {
            ranges.push_back(r);
          }
          r = detail::Range(i);
        }
      };
      /* iterate over all entries and form the ranges for non-zero and allocated elements */
      for (size_type i = 0; i < count(); ++i) {
        if (s.is_nonzero(i)) {
          add_to_range(i, rnz, m_non_zero_ranges);
          add_to_range(i, ra,  m_allocated_ranges);
        } else if (s.is_allocated(i)) {
          add_to_range(i, ra,  m_allocated_ranges);
        }
      }
    }

    /* apply sparsity information from input
     * the count must be the same on both sparsity objects
     * and both sparsity objects must point to the same memory space */
    template<typename Derived_, typename Value_>
    void apply_sparsity(const RangeSparsityBase<Derived_, Value_>& s) {
      m_non_zero_ranges = s.m_non_zero_ranges;
      m_allocated_ranges = s.m_allocated_ranges;
    }

    /**
     * Writes the SparseArrayBase byte encoding of the first n entries into dest
     * in O(n + #ranges), walking the ranges directly instead of querying
     * is_nonzero()/is_allocated() per index. Used by detail::sparsity_to_bytes.
     * Relies on every non-zero entry also being allocated.
     */
    void to_bytes(detail::SparsityState* dest, size_type n) const {
      std::fill(dest, dest + n, detail::SparsityState::SPARSE);
      auto fill_ranges = [&](const std::vector<detail::Range>& ranges, detail::SparsityState state) {
        for (const auto& r : ranges) {
          assert(r.from >= 0 && r.from <= r.to);
          if (static_cast<size_type>(r.from) >= n) continue;
          const size_type to = std::min(static_cast<size_type>(r.to) + 1, n);
          std::fill(dest + r.from, dest + to, state);
        }
      };
      fill_ranges(m_allocated_ranges, detail::SparsityState::ALLOCATED);
      fill_ranges(m_non_zero_ranges,  detail::SparsityState::NONZERO_ALLOCATED);
    }


    template <typename Archive>
    void serialize(Archive &ar) {
      ar & m_non_zero_ranges & m_allocated_ranges;
    }

    template <typename Archive>
    void serialize(Archive &ar, const unsigned int) {
      serialize(ar);
    }

    using iterator = sparsity_iterator;

    iterator begin_nonzero() const {
      return iterator(m_non_zero_ranges.begin(), m_non_zero_ranges.end());
    }

    iterator end_nonzero() const {
      return iterator(m_non_zero_ranges.end(), m_non_zero_ranges.end());
    }

    iterator begin_allocated() const {
      return iterator(m_allocated_ranges.begin(), m_allocated_ranges.end());
    }

    iterator end_allocated() const {
      return iterator(m_allocated_ranges.end(), m_allocated_ranges.end());
    }
  };


  template<typename Derived, typename ValueType>
  struct sparsity_traits<RangeSparsityBase<Derived, ValueType>> {
    using derived_type = Derived;
    using value_type = ValueType;
    template<typename T, typename U>
    using sparsity_type = RangeSparsityBase<T, U>;
    static constexpr bool is_sparse() { return true; }
    /**
     * Whether the sparsity information is stored inline with the data.
     * If true, query the space_required() function to get the additional space needed.
     */
    static constexpr bool inline_storage() { return false; }
    /**
     * Whether the sparsity information allocates additional storage.
     */
    static constexpr bool allocates_storage() { return true; }

    /**
     * How much additional space (in units of size_type) is required to store the sparsity information.
     */
    template<std::size_t NDIM>
    static size_type required_space(const std::array<size_type, NDIM>&) {
      // worst case: every entry is its own range
      return 0;
    }

    static constexpr std::string name() {
      return "RangeSparsityBase";
    }
  };



  /**
   * Sparsity information for a dense tensor.
   */

  /**
   * View for sparsity information of a dense tensor.
   */
  template<typename Derived, typename ValueType>
  struct DenseViewBase {

    using derived_type = Derived;
    using value_type = ValueType;
    using sparsity_type = DenseViewBase<Derived, ValueType>;


  private:

    SCOPE size_type dim0() const {
      return static_cast<const Derived*>(this)->dim(0);
    }

  public:


    constexpr DenseViewBase() = default;

    /**
     * Returns the offset to the data portion of the tensor.
     */
    SCOPE constexpr std::size_t data_offset() const {
      return 0;
    }


    /**
     * Returns true if the i'th element in the sparse dimension is non-zero.
     */
    SCOPE bool is_nonzero(std::size_t i) const {
      return dim0() > 0;
    }

    /**
     * Returns true if the i'th element in the sparse dimension is non-zero.
     */
    SCOPE bool is_zero(std::size_t i) const {
      return dim0() == 0;
    }

    SCOPE bool is_any_nonzero() const {
      return dim0() > 0;
    }

    SCOPE bool is_all_nonzero() const {
      return dim0() > 0;
    }

    SCOPE std::size_t count_nonzero() const {
      return dim0();
    }

    /**
     * Returns the size of the sparse dimension (dimension 0).
     */
    SCOPE std::size_t count() const {
      return dim0();
    }


    /**
     * Returns true if the i'th entry in the sparse dimension is allocated (non-zero or zero).
     */
    SCOPE bool is_allocated(std::size_t i) const {
      return dim0() > 0;
    }

    SCOPE size_type count_allocated() const {
      return dim0();
    }

    /**
     * Returns the offset in the data portion corresponding to the i'th element.
     */
    SCOPE size_type offset_of(size_type i) const {
      if (dim0() == 0) {
        return 0;
      }
      /* count the size of each non-zero tensor in the 1:NDIM-1 dimensions */
      size_type data_size = 1;
      if (Derived::ndim() > 1) {
        auto dims = static_cast<const Derived*>(this)->dims();
        data_size = dims[1];
        for (size_type i = 2; i < static_cast<const Derived*>(this)->ndim(); ++i) {
          data_size *= dims[i];
        }
      }
      return i*data_size;
    }

    SCOPE value_type* data() {
      return static_cast<Derived*>(this)->storage();
    }

    SCOPE const value_type* data() const {
      return static_cast<const Derived*>(this)->storage();
    }
  };


  template<typename Derived, typename ValueType>
  struct sparsity_traits<DenseViewBase<Derived, ValueType>> {
    using derived_type = Derived;
    using value_type = ValueType;
    template<typename T, typename U>
    using sparsity_type = DenseViewBase<T, U>;
    static constexpr bool is_sparse() { return false; }
    /**
     * Whether the sparsity information is stored inline with the data.
     * If true, query the space_required() function to get the additional space needed.
     */
    static constexpr bool inline_storage() { return false; }
    /**
     * Whether the sparsity information allocates additional storage.
     */
    static constexpr bool allocates_storage() { return false; }
    /**
     * How much additional space (in units of size_type) is required to store the sparsity information.
     */
    template<std::size_t NDIM>
    static constexpr size_type required_space(const std::array<size_type, NDIM>&) {
      return 0;
    }

    static constexpr std::string name() {
      return "DenseViewBase";
    }
  };

  namespace concepts {
    template<typename T,
             typename DerivedType = typename sparsity_traits<std::decay_t<T>>::derived_type,
             typename ValueType = typename sparsity_traits<std::decay_t<T>>::value_type>
    concept SparsityBase = std::is_same_v<T, DenseViewBase<DerivedType, ValueType>> ||
                          std::is_same_v<T, SparseArrayBase<DerivedType, ValueType>> ||
                          std::is_same_v<T, RangeSparsityBase<DerivedType, ValueType>>;
  } // namespace concepts

  /**
   * Traits for sparsity views.
   */
  template<typename T>
  constexpr bool is_sparsity_view_v = sparsity_traits<std::decay_t<T>>::is_sparse();


  inline std::ostream& operator<<(std::ostream& os, const concepts::SparsityBase auto& si) {
    auto count = si.count();
    os << "[" << count << ": ";
    for (size_type i = 0; i < count; ++i) {
      if (si.is_nonzero(i)) {
        os << "N";
      } else if (si.is_allocated(i)) {
        os << "A";
      } else {
        os << "Z";
      }
      if (i + 1 < count) {
        os << ",";
      }
    }
    os << "]";
    return os;
  }


} // namespace mra

#endif // MRA_TENSOR_SPARSITY_H
