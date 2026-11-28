#ifndef MRA_TENSORVIEW_H
#define MRA_TENSORVIEW_H

#include <algorithm>
#include <numeric>
#include <array>
#include <tuple>

#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensoriter.h"
#include "mra/tensor/sparsity.h"
#include "mra/misc/integer.h"
#include "mra/tensor/dimensions.h"

namespace mra {


  // fwd-decl
  template<typename T, Dimension NDIM, template<typename, typename> typename Sparsity, typename Dims = DynamicDimensions<NDIM>>
  class TensorView;

  template<typename T, Dimension NDIM, typename Dims = DynamicDimensions<NDIM>>
  using DenseTensorView = TensorView<T, NDIM, DenseViewBase, Dims>;

  template<typename T, Dimension NDIM, typename Dims = DynamicDimensions<NDIM>>
  using SparseTensorView = TensorView<T, NDIM, SparseArrayBase, Dims>;

  namespace detail {

    /**
     * Type trait to check for TensorView types
     */
    template<typename T>
    struct is_tensorview  : std::false_type { };

    template<typename T, Dimension NDIM, template<typename, typename> typename Sparsity, typename Dims>
    struct is_tensorview<TensorView<T, NDIM, Sparsity, Dims>> : std::true_type { };

    template<typename T>
    constexpr bool is_tensorview_v = is_tensorview<std::decay_t<T>>::value;

    /**
     * Type trait to check whether a type is a std::array.
     */
    template<typename T>
    struct is_std_array : std::false_type { };

    template<typename T, std::size_t N>
    struct is_std_array<std::array<T, N>> : std::true_type { };

    template<typename T>
    constexpr bool is_std_array_v = is_std_array<std::decay_t<T>>::value;

    template<typename T>
    struct tensor_view_ndim;

    template<typename T, Dimension NDIM, template<typename, typename> typename Sparsity, typename Dims>
    struct tensor_view_ndim<TensorView<T, NDIM, Sparsity, Dims>> : std::integral_constant<Dimension, NDIM> { };

    template<typename T>
    constexpr Dimension tensor_view_ndim_v = tensor_view_ndim<std::decay_t<T>>::value;

    template<typename T, typename Enabler = void>
    struct is_sparse_tensorview : std::false_type { };

    template<typename T, Dimension NDIM, template<typename, typename> typename Sparsity, typename Dims>
    struct is_sparse_tensorview<TensorView<T, NDIM, Sparsity, Dims>,
                                std::enable_if_t<is_sparsity_view_v<typename TensorView<T, NDIM, Sparsity, Dims>::sparsity_type>>>
    : std::true_type { };

  } // namespace detail

  namespace concepts {
    /**
     * Concept for a TensorView with NDIM dimensions.
     * The NDIM argument is optional to enforce a specific number of dimensions.
     */
    template<typename T, Dimension NDIM = std::decay_t<T>::ndim()>
    concept TensorView = mra::detail::is_tensorview_v<T> && (detail::tensor_view_ndim_v<T> == NDIM);

    /**
     * Concept for a dense TensorView with NDIM dimensions.
     */
    template<typename T, Dimension NDIM = std::decay_t<T>::ndim()>
    concept DenseTensorView = mra::detail::is_tensorview_v<T> && (detail::tensor_view_ndim_v<T> == NDIM) && !detail::is_sparse_tensorview<T>::value;

    /**
     * Concept for an array of TensorViews with NDIM dimensions and size N.
     */
    template<typename T, Dimension NDIM = T::value_type::ndim(), std::size_t N = std::tuple_size_v<T>>
    concept TensorViewArray = mra::detail::is_std_array_v<T> && TensorView<typename T::value_type, NDIM> && (T::value_type::ndim() == NDIM);


    /**
     * Concept for an array of TensorViews with NDIM dimensions and size N.
     */
    template<typename T, Dimension NDIM = T::value_type::ndim(), std::size_t N = std::tuple_size_v<T>>
    concept DenseTensorViewArray = mra::detail::is_std_array_v<T>
                                  && TensorView<typename T::value_type, NDIM>
                                  && (T::value_type::ndim() == NDIM)
                                  && !detail::is_sparse_tensorview<typename T::value_type>::value;

  } // namespace concepts


  namespace detail {
    /**
     * Broadcasts a single value to construct a DimsT with N copies of it --
     * used by TensorView::make_dims() for the "one dimension provided,
     * populate all NDIM dimensions with it" case. Written as a top-level
     * function template taking the index_sequence as an explicit parameter,
     * rather than as a nested generic lambda (`[]<std::size_t... Is>(...){...}`)
     * at the call site inside make_dims() (itself a member of the templated,
     * abbreviated-auto-heavy TensorView class) -- that nested-lambda-inside-
     * template-inside-template shape is the same pattern that reliably
     * confuses nvcc's EDG front end elsewhere in this codebase (see e.g.
     * muopxv_fast's comment in mra/kernels/convolution.h, or
     * find_nth_nonzero_any_with_result in mra/tensor/sparsity.h for the
     * exact same fix applied to a different function).
     */
    template<typename DimsT, typename ValT, std::size_t... Is>
    SCOPE DimsT broadcast_dims(ValT dim0, std::index_sequence<Is...>) {
      return DimsT(((void)Is, dim0)...);
    }

    template<Dimension I, typename TensorT, typename Fn, typename... Args>
    SCOPE void foreach_idxs_impl(const TensorT& t, Fn&& fn, Args... args)
    {
      constexpr Dimension NDIM = std::decay_t<decltype(t)>::ndim();
#ifdef HAVE_DEVICE_ARCH
      /* distribute the last three dimensions across the z, y, x dimension of the block */
      if constexpr (I == NDIM-3) {
        for (size_type i = threadIdx.z; i < t.dim(I); i += blockDim.z) {
          foreach_idxs_impl<I+1>(t, std::forward<Fn>(fn), args..., i);
        }
      } else if constexpr (I == NDIM-2) {
        for (size_type i = threadIdx.y; i < t.dim(I); i += blockDim.y) {
          foreach_idxs_impl<I+1>(t, std::forward<Fn>(fn), args..., i);
        }
      } else if constexpr (I == NDIM-1) {
        for (size_type i = threadIdx.x; i < t.dim(I); i += blockDim.x) {
          fn(args..., i);
        }
      } else {
        /* general index (NDIM > 3)*/
        for (size_type i = 0; i < t.dim(I); ++i) {
          foreach_idxs_impl<I+1>(t, std::forward<Fn>(fn), args..., i);
        }
      }
#else  // HAVE_DEVICE_ARCH
      if constexpr (I < NDIM-1) {
        for (size_type i = 0; i < t.dim(I); ++i) {
          foreach_idxs_impl<I+1>(t, std::forward<Fn>(fn), args..., i);
        }
      } else {
        for (size_type i = 0; i < t.dim(I); ++i) {
          fn(args..., i);
        }
      }
#endif // HAVE_DEVICE_ARCH
      SYNCTHREADS();
    }
  } // namespace detail

  /* invoke fn for each NDIM index set */
  template<typename TensorT, typename Fn>
  SCOPE void foreach_idxs(const TensorT& t, Fn&& fn) {
    detail::foreach_idxs_impl<0>(t, std::forward<Fn>(fn));
  }

  /* invoke fn for each flat index */
  template<typename TensorT, typename Fn>
  SCOPE void foreach_idx(const TensorT& t, Fn&& fn) {
    size_type tid = thread_id();
    for (size_type i = tid; i < t.size(); i += block_size()) {
      fn(i);
    }
    SYNCTHREADS();
  }

  namespace detail {

    template <typename TensorT, Dimension NDIM>
    struct base_tensor_iterator {
      size_type count;
      const TensorT& t;
      std::array<size_type, std::max(Dimension(1), NDIM)> indx = {};

      constexpr base_tensor_iterator (size_type count, const TensorT& t)
      : count(count)
      , t(t)
      {}

      void inc() {
        MRA_ASSERT(count < t.size());
        count++;
        for (int d=int(NDIM)-1; d>=0; --d) { // must be signed loop variable!
          indx[d]++;
          if (indx[d]<t.dim(d)) {
            break;
          } else {
            indx[d] = 0;
          }
        }
      }

      const auto& index() const {return indx;}
    };
  } // namespace detail


  class Slice {
  public:
    using size_type = int;
    static constexpr size_type END = std::numeric_limits<size_type>::max();
    size_type start;  //< Start of slice (must be signed type)
    size_type finish; //< Exclusive end of slice (must be signed type)
    size_type stride;   //< Stride for slice (must be signed type)
    size_type count;  //< Number of elements in slice (not known until dimension is applied; negative indicates not computed)

    SCOPE Slice() : start(0), finish(END), stride(1), count(-1) {}; // indicates entire range
    SCOPE Slice(size_type start) : start(start), finish(start+1), stride(1) {} // a single element
    SCOPE Slice(size_type start, size_type end, size_type stride=1) : start(start), finish(end), stride(stride) {};

    /// Once we know the dimension we adjust the start/end/count/finish to match, and do sanity checks
    SCOPE void apply_dim(size_type dim) {
        if (start == END) {start = dim-1;}
        else if (start < 0) {start += dim;}

        if (finish == END && stride > 0) {finish = dim;}
        else if (finish == END && stride < 0) {finish = -1;}
        else if (finish < 0) {finish += dim;}

        count = std::max(size_type(0),((finish-start-stride/std::abs(stride))/stride+1));
        MRA_ASSERT((count==0) || ((count<=dim) && (start>=0 && start<=dim)));
        finish = start + count*stride; // finish is one past the last element
    }

    struct iterator {
      size_type value;
      const size_type stride;
      iterator (size_type value, size_type stride) : value(value), stride(stride) {}
      operator size_type() const {return value;}
      size_type operator*() const {return value;}
      iterator& operator++ () {value+=stride; return *this;}
      bool operator!=(const iterator&other) {return value != other.value;}
    };

    iterator begin() const {MRA_ASSERT(count>=0); return iterator(start,stride); }
    iterator end() const {MRA_ASSERT(count>=0); return iterator(finish,stride); }

    SCOPE Slice& operator=(const Slice& other) {
      if (this != &other) {
        start = other.start;
        finish = other.finish;
        stride = other.stride;
        count = other.count;
      }
      return *this;
    }
  }; // Slice



  template<concepts::TensorView TV>
  class TensorSlice {

  public:
    using view_type = TV;
    using value_type = typename view_type::value_type;
    using const_value_type = typename view_type::const_value_type;
    using sparsity_type = typename view_type::sparsity_type;

    SCOPE static constexpr Dimension ndim() { return TV::ndim(); }

    SCOPE static constexpr bool is_tensor() { return true; }

  private:
    value_type* m_ptr;
    std::array<Slice, ndim()> m_slices;

    // Computes index in dimension d for underlying tensor using slice info

    template<std::size_t I, std::size_t... Is, typename Arg, typename... Args>
    SCOPE size_type offset_helper(std::index_sequence<I, Is...>, Arg arg, Args... args) const {
      size_type idx = (m_slices[I].start + arg)*m_slices[I].stride;
      if constexpr (sizeof...(Args) > 0) {
        idx += offset_helper(std::index_sequence<Is...>{}, std::forward<Args>(args)...);
      }
      return idx;
    }

    template<typename Fn, typename... Args, std::size_t I, std::size_t... Is>
    SCOPE void last_level_op_helper(Fn&& fn, std::index_sequence<I, Is...>, Args... args) {
      if constexpr (sizeof...(Is) == 0) {
        fn(args...);
      } else {
        /* iterate over this dimension and recurse down one */
        for (std::size_t i = 0; i < m_slices[I].count; ++i) {
          last_level_op_helper(std::forward<Fn>(fn), std::index_sequence<Is...>{}, args..., i);
        }
      }
    }

    SCOPE size_type offset(size_type i) const {
      size_type offset = 0;
      size_type idx    = i;
      for (int d = ndim()-1; d >= 0; --d) {
        offset += ((idx%m_slices[d].count)+m_slices[d].start)*m_slices[d].stride;
        idx    /= m_slices[d].count;
      }
      return offset;
    }

  public:
    TensorSlice() = delete; // slice is useless without a view

    SCOPE TensorSlice(view_type& view, const std::array<Slice,ndim()>& slices)
    : m_ptr(view.data())
    , m_slices(slices)
    {
      /* adjust the slice dimensions to the tensor */
      auto view_slices = view.slices();
      size_type stride = 1;
      for (ssize_type d = ndim()-1; d >= 0; --d) {
        m_slices[d].apply_dim(view.dim(d));
        /* stride stores the stride in the original TensorView */
        m_slices[d].stride *= stride;
        stride *= view.dim(d);
        /* account for the stride of the underlying view */
        m_slices[d].stride *= view_slices[d].stride;
        /* adjust the start relative to the underlying view */
        m_slices[d].start += view_slices[d].start * view_slices[d].stride;
      }
    }

    TensorSlice(TensorSlice&& other) = default;
    TensorSlice(const TensorSlice& other) = default;

    /// Returns the base pointer
    SCOPE value_type* data() {
      return m_ptr;
    }

    /// Returns the const base pointer
    SCOPE const value_type* data() const {
      return m_ptr;
    }

    /// Returns number of elements in the tensor at runtime
    SCOPE size_type size() const {
      size_type nelem = 1;
      for (size_type d = 0; d < ndim(); ++d) {
          nelem *= m_slices[d].count;
      }
      return nelem;
    }

    /// Returns size of dimension d at runtime
    SCOPE size_type dim(size_type d) const { return m_slices[d].count; }

    /// Returns array containing size of each dimension at runtime
    SCOPE std::array<size_type, ndim()> dims() const {
      std::array<size_type, ndim()> dimensions;
      for (size_type d = 0; d < ndim(); ++d) {
        dimensions[d] = m_slices[d].count;
      }
      return dimensions;
    }

    SCOPE std::array<Slice, ndim()> slices() const {
      return m_slices;
    }

    SCOPE value_type& operator[](size_type i) {
      return m_ptr[offset(i)];
    }

    SCOPE const_value_type& operator[](size_type i) const {
      return m_ptr[offset(i)];
    }

    template <typename...Args>
    SCOPE auto& operator()(Args...args) {
      static_assert(ndim() == sizeof...(Args), "TensorSlice number of indices must match dimension");
      return m_ptr[offset_helper(std::index_sequence_for<Args...>{}, std::forward<Args>(args)...)];
    }

    template <typename...Args>
    SCOPE const auto& operator()(Args...args) const {
      static_assert(ndim() == sizeof...(Args), "TensorSlice number of indices must match dimension");
      return m_ptr[offset_helper(std::index_sequence_for<Args...>{}, std::forward<Args>(args)...)];
    }

    /// Fill with scalar
    /// Device: assumes this operation is called by all threads in a block
    /// Host: assumes this operation is called by a single CPU thread
    template <typename X=TensorSlice<TV>>
    typename std::enable_if<!std::is_const_v<TensorSlice>,X&>::type
    SCOPE operator=(const value_type& value) {
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = value; });
      return *this;
    }

    /// Scale by scalar
    /// Device: assumes this operation is called by all threads in a block
    /// Host: assumes this operation is called by a single CPU thread
    template <typename X=TensorSlice<TV>>
    typename std::enable_if<!std::is_const_v<TensorSlice>,X&>::type
    SCOPE operator*=(const value_type& value) {
      foreach_idx(*this, [&](size_type i){ this->operator[](i) *= value; });
      return *this;
    }


    /// Copy into patch
    /// Device: assumes this operation is called by all threads in a block
    /// Host: assumes this operation is called by a single CPU thread
    typename std::enable_if<!std::is_const_v<TV>,TensorSlice&>::type
    SCOPE operator=(const TensorSlice& other) {
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = other[i]; });
      return *this;
    }

    /// Accumulate into patch
    /// Device: assumes this operation is called by all threads in a block
    /// Host: assumes this operation is called by a single CPU thread
    ///
    /// Written with an explicit template parameter + requires clause rather
    /// than an abbreviated `concepts::TensorView<...> auto` parameter: same
    /// reason as operator=(const U&) below -- the abbreviated form here
    /// reliably crashed nvcc's cicc (a stack overflow inside the EDG front
    /// end, the AOT counterpart of the NVRTC crash documented below). Unlike
    /// operator=, this one doesn't need concepts::DenseTensorView (which
    /// requires a fully-defined TensorView), so it stays defined in-class.
    template<typename U>
    requires concepts::TensorView<U, TV::ndim()>
    typename std::enable_if<!std::is_const_v<TV>,TensorSlice&>::type
    SCOPE operator+=(const U& other) {
      foreach_idx(*this, [&](size_type i){ this->operator[](i) += other[i]; });
      return *this;
    }


    /// Copy into patch
    /// Defined below once we know TensorView
    /// Device: assumes this operation is called by all threads in a block
    /// Host: assumes this operation is called by a single CPU thread
    ///
    /// Written with an explicit template parameter + requires clause rather
    /// than an abbreviated `concepts::DenseTensorView<...> auto` parameter:
    /// that form, combined with being defined out-of-line below (required
    /// since concepts::DenseTensorView needs the full TensorView, defined
    /// after TensorSlice), reliably crashed NVRTC during JIT compilation
    /// (see spike/nvrtc/tensorslice_repro.cc) even though it compiles fine
    /// under nvcc/hipcc/host compilers.
    template<typename U>
    requires concepts::DenseTensorView<U, TV::ndim()>
    SCOPE TensorSlice& operator=(const U& view);
  };


  namespace detail {

    template<typename TensorViewT>
    struct tensor_view_ndim<TensorSlice<TensorViewT>> : std::integral_constant<Dimension, TensorViewT::ndim()> { };
    template<typename TensorViewT>
    struct is_tensorview<TensorSlice<TensorViewT>> : std::true_type { };

  } // namespace detail




  template<typename T, Dimension NDIM, template<typename, typename> typename Sparsity, typename DimsType>
  class TensorView : public Sparsity<TensorView<T, NDIM, Sparsity, DimsType>, T> {
  private:
    template<Dimension M>
    using subview_dims_type = decltype(std::declval<DimsType>().subdims(Int<NDIM-M>{}));

  public:
    using value_type = T;
    using const_value_type = std::add_const_t<value_type>;
    using sparsity_type = Sparsity<TensorView<T, NDIM, Sparsity, DimsType>, T>;
    using dims_type = DimsType;
    template<typename U, Dimension M>
    using subview_type = TensorView<U, M, DenseViewBase, subview_dims_type<M>>;
    template<typename U, Dimension M>
    using const_subview_type = TensorView<const U, M, DenseViewBase, subview_dims_type<M>>;
    SCOPE static constexpr Dimension ndim() { return NDIM; }
    SCOPE static constexpr bool is_tensor() { return true; }

    SCOPE static constexpr bool is_sparse() { return is_sparsity_view_v<sparsity_type>; }

    template<typename U, Dimension M, template<typename, typename> typename S, typename D>
    friend class TensorView;

  protected:

    template<size_type I, typename... Dims>
    SCOPE size_type offset_impl(size_type idx, Dims... idxs) const {
      /**
       * Special handling for first dimension to account for sparsity.
       */
      size_type offset = 0;
      if constexpr (I == 0) {
        if (this->is_zero(idx)) {
          /* no entry, return zero */
          return 0;
        } else {
          /* adjust the index based on which entries are allocated */
          offset = this->offset_of(idx);
        }
      } else {
        auto dims = m_dims.array();
        offset = idx*std::reduce(&dims[I+1], &dims[ndim()], 1, std::multiplies<size_type>{});
      }
      if constexpr (sizeof...(idxs) == 0) {
        return offset;
      } else {
        return offset + offset_impl<I+1>(std::forward<Dims>(idxs)...);
      }
    }

    template<typename... Dims>
    SCOPE auto subview_info(Dims... idxs) const {
      size_type offset = 0;
      if (this->data() != nullptr) {
        std::array<size_type, sizeof...(Dims)> indices = {static_cast<size_type>(idxs)...};
        // sanity check that indices are within bounds
        for (size_type i = 0; i < indices.size(); ++i) {
          MRA_ASSERT(indices[i] < dim(i));
        }
        offset = offset_impl<0>(std::forward<Dims>(idxs)...);
      }
      constexpr const Dimension noffs = sizeof...(Dims);
      return std::make_pair(offset, m_dims.subdims(Int<noffs>{}));
    }

    template<typename... Dims>
    SCOPE auto make_dims(Dims... dims) {
      static_assert(sizeof...(Dims) == NDIM || sizeof...(Dims) == 1,
                    "Number of arguments does not match number of Dimensions. "
                    "A single argument for all dimensions may be provided.");
      if constexpr (sizeof...(Dims) == NDIM) {
        return dims_type(dims...);
      } else {
        // provided 1 dimension, populate it to all other dimensions -- see
        // detail::broadcast_dims's comment for why this isn't a nested
        // lambda here.
        return detail::broadcast_dims<dims_type>(dims..., std::make_index_sequence<NDIM>{});
      }
    }

  public:
    TensorView() = default; // needed for __shared__ construction

    template<typename... Dims>
    SCOPE explicit TensorView(T *ptr, Dims... dims)
    : m_dims(make_dims(dims...))
    , m_ptr(ptr)
    { }

    SCOPE explicit TensorView(T *ptr, const dims_type& dims)
    : m_dims(dims)
    , m_ptr(ptr)
    { }

    template<typename S, typename... Dims>
    requires(!std::is_const_v<T> && std::is_same_v<S, T>)
    SCOPE explicit TensorView(const S *ptr, Dims... dims)
    : TensorView(const_cast<T*>(ptr), std::forward<Dims>(dims)...) // remove const, we store a non-const pointer internally
    { }

    template<typename S>
    requires(!std::is_const_v<T> && std::is_same_v<S, T>)
    SCOPE explicit TensorView(const S *ptr, const dims_type& dims)
    : TensorView(const_cast<T*>(ptr), dims) // remove const, we store a non-const pointer internally
    { }

    //TensorView(TensorView&& other) = default;
    TensorView(const TensorView& other) = default;

    /**
     * Converting constructor from a non-const view to a const view of the same
     * sparsity and dimensions type. Sparsity bases of views are stateless (sparsity
     * information lives in the storage), so copying pointer and dims is sufficient.
     */
    template<typename U>
    requires(std::is_const_v<T> && !std::is_const_v<U> && std::is_same_v<const U, T>)
    SCOPE TensorView(const TensorView<U, NDIM, Sparsity, DimsType>& other)
    : m_ptr(other.m_ptr)
    , m_dims(other.m_dims)
    { }

    ~TensorView() = default;

    //TensorView& operator=(TensorView&& other) = default;

    /**
     * Copy assignment from an lvalue of the same type.
     *
     * For a non-const T this copies values into the patch, regardless of whether
     * the source is const or not: `a = b` must not change meaning with the
     * constness of b. Previously only a templated operator handled non-const
     * sources, so a `const TensorView&` source fell through to the implicit
     * copy-assignment and silently rebound the pointer instead of writing values.
     * For a const T there is nothing to write into, so this rebinds the view.
     *
     * Rebinding a non-const view goes through the move-assignments below,
     * e.g. `s = DenseTensorView<T,NDIM>(ptr, dims);`.
     *
     * Device: assumes this operation is called by all threads in a block, synchronizes
     * Host: assumes this operation is called by a single CPU thread
     */
    SCOPE TensorView& operator=(const TensorView& other) {
      if constexpr (std::is_const_v<T>) {
        m_dims = other.m_dims;
        m_ptr = other.m_ptr;
      } else {
        if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #6");
        if (other.data() == nullptr) {
          foreach_idx(*this, [&](size_type i){ this->operator[](i) = value_type{}; });
        } else {
          foreach_idx(*this, [&](size_type i){ this->operator[](i) = other[i]; });
        }
      }
      return *this;
    }

    /**
     * Move assignment: rebinds the view. Non-template, so an exact-type rvalue
     * always binds here rather than to the copy-assignment above (rvalue-ref vs
     * const lvalue-ref between two non-templates), without relying on nvcc's
     * ranking of templated candidates. The templated overload below handles
     * sources with different dimension types.
     */
    SCOPE TensorView& operator=(TensorView&& other) {
      m_dims = other.m_dims;
      m_ptr = other.m_ptr;
      other.m_ptr = nullptr;
      return *this;
    }

    /**
     * Move constructor for non-const TensorView from non-const TensorView.
     * A static assert protects from cases where the source is const and the T is not.
     * This overload catches assignments like:
     *    SHARED DenseTensorView<float, 3> b;
     *    a = const_input_tensor(0); // returns a subview of const_input_tensor which is of type TensorView<const float, 3>
     *
     * This overload is important to prevent accidental use of the copy-assignment operator `operator=(const TensorView auto& other)`,
     * which would try to assign values. We assume that move semantics are only used to construct tensors.
     */
    template<typename U, typename OtherDims>
    SCOPE TensorView& operator=(TensorView<U, NDIM, Sparsity, OtherDims>&& other) {
      static_assert(std::is_same_v<U, T>, "Can only move from TensorView of same type. Make sure source and destination have the same T.");
      m_dims = other.m_dims;
      m_ptr = other.m_ptr;
      other.m_ptr = nullptr;
      return *this;
    }

    /**
     * Returns the number of allocated elements in the tensor.
     */
    SCOPE size_type size() const {
      return this->count_allocated() * m_dims.subdims(Int<1>{}).product();
    }

    SCOPE size_type dim(Dimension d) const {
      return m_dims[d];
    }

    SCOPE const auto& dims() const {
      return m_dims;
    }

    /**
     * Returns true if the view has no allocated storage or zero size.
     */
    SCOPE bool empty() const {
      return this->data() == nullptr || this->size() == 0;
    }

    SCOPE size_type stride(size_type d) const {
      size_type s = 1;
      for (size_type i = d+1; i < ndim(); ++i) {
        s *= m_dims[i];
      }
      return s;
    }

    /**
     * Array-style flattened access.
     * Returns a reference to the i-th allocated element.
     **/
    SCOPE value_type& operator[](size_type i) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #1");
      return this->data()[i];
    }

    /**
     * Array-style flattened access.
     * Returns a reference to the i-th allocated element.
     **/
    SCOPE const_value_type operator[](size_type i) const {
      if (this->data() == nullptr) return const_value_type{};
      return this->data()[i];
    }

    /* return the offset for the provided indexes */
    template<typename... Dims>
    requires(sizeof...(Dims) == NDIM && (std::is_integral_v<Dims>&&...))
    SCOPE size_type offset(Dims... idxs) const {
      return offset_impl<0>(std::forward<Dims>(idxs)...);
    }

    /* access host-side elements */
    template<typename... Dims>
    requires(!std::is_const_v<std::remove_reference_t<T>> && sizeof...(Dims) == NDIM && (std::is_integral_v<Dims>&&...))
    SCOPE value_type& operator()(Dims... idxs) {
      std::array<size_type, sizeof...(Dims)> indices = {static_cast<size_type>(idxs)...};
      for (size_type i = 0; i < indices.size(); ++i) {
        MRA_ASSERT(indices[i] < dim(i));
      }
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #2");
      if (is_sparse() && this->is_zero(indices[0])) {
        THROW("TensorView: non-const attempt to access unallocated sparse subview or element");
      }
      return this->data()[offset(std::forward<Dims>(idxs)...)];
    }

    /* access host-side elements */
    template<typename... Dims>
    requires(sizeof...(Dims) == NDIM && (std::is_integral_v<Dims>&&...))
    SCOPE const_value_type operator()(Dims... idxs) const {
      if (this->data() == nullptr) {
        return T{};
      } else {
        // let's hope the compiler will hoist this out of loops
        std::array<size_type, sizeof...(Dims)> indices = {static_cast<size_type>(idxs)...};
        if (is_sparse() && this->is_zero(indices[0])) {
          return T{};
        }
        for (size_type i = 0; i < indices.size(); ++i) {
          MRA_ASSERT(indices[i] < dim(i));
        }
        return this->data()[offset(std::forward<Dims>(idxs)...)];
      }
    }

    /**
     * Return a TensorView<T, (NDIM-M)> to a subview using the provided first M indices.
     */
    template<typename... Dims>
    requires(sizeof...(Dims) < NDIM-1 && (std::is_integral_v<Dims>&&...) && !std::is_const_v<T>)
    SCOPE subview_type<T, NDIM-sizeof...(Dims)-1> operator()(size_type idx0, Dims... idxs) {
      constexpr Dimension ndim = NDIM - sizeof...(Dims) - 1;
      auto [offset, dims] = subview_info(idx0, std::forward<Dims>(idxs)...);
      if (this->is_zero(idx0)) {
        if constexpr (!std::is_const_v<T>) {
          THROW("TensorView: non-const attempt to access unallocated sparse subview or element");
        }
        return subview_type<T, ndim>(nullptr, dims); // return a view with nullptr data
      }
      return subview_type<T, ndim>(&(this->data()[offset]), dims);
    }

    template<typename... Dims>
    requires(sizeof...(Dims) < NDIM-1 && (std::is_integral_v<Dims>&&...))
    SCOPE const_subview_type<T, NDIM-sizeof...(Dims)-1> operator()(size_type idx0, Dims... idxs) const {
      auto [offset, dims] = subview_info(idx0, std::forward<Dims>(idxs)...);
      constexpr Dimension ndim = NDIM - sizeof...(Dims) - 1;
      if (this->m_ptr == nullptr || this->is_zero(idx0)) {
        return const_subview_type<T, ndim>(nullptr, dims); // return a view with nullptr data
      }
      return const_subview_type<T, ndim>(&(this->data()[offset]), dims);
    }

    /**
     * Same as the const operator()(idx0), for a caller that knows how many entries before
     * idx0 are allocated (n_before, e.g. counted while visiting the entries in order): a
     * sparse view then needs no count of its own (see offset_of).
     */
    SCOPE const_subview_type<T, NDIM-1> at_allocated(size_type idx0, size_type n_before) const requires(NDIM > 1) {
      auto dims = m_dims.subdims(Int<1>{});
      if (this->m_ptr == nullptr || this->is_zero(idx0)) {
        return const_subview_type<T, NDIM-1>(nullptr, dims);
      }
      size_type offset;
      if constexpr (is_sparse()) {
        offset = n_before * dims.product();
      } else {
        offset = offset_impl<0>(idx0);
      }
      return const_subview_type<T, NDIM-1>(&(this->data()[offset]), dims);
    }

#if defined(HAVE_DEVICE_ARCH)
    /**
     * Same as operator()(idx0), computed cooperatively by the calling warp: all existing
     * lanes of the warp must call it and all of them get the view. On a sparse view the
     * offset of entry idx0 is counted by offset_of_warp (O(idx0/256) steps) rather than
     * serially by offset_of (O(idx0)).
     */
    /* non-const: the storage of an allocated entry even if it is zero, to be written */
    DEVSCOPE subview_type<T, NDIM-1> at_warp(size_type idx0) requires(NDIM > 1 && !std::is_const_v<T>) {
      auto dims = m_dims.subdims(Int<1>{});
      if (this->m_ptr == nullptr || (is_sparse() && !this->is_allocated(idx0))) {
        return subview_type<T, NDIM-1>(nullptr, dims);
      }
      return subview_type<T, NDIM-1>(&(this->data()[warp_offset(idx0)]), dims);
    }

    DEVSCOPE const_subview_type<T, NDIM-1> at_warp(size_type idx0) const requires(NDIM > 1) {
      auto dims = m_dims.subdims(Int<1>{});
      if (this->m_ptr == nullptr || this->is_zero(idx0)) {
        return const_subview_type<T, NDIM-1>(nullptr, dims);
      }
      return const_subview_type<T, NDIM-1>(&(this->data()[warp_offset(idx0)]), dims);
    }

  private:
    DEVSCOPE size_type warp_offset(size_type idx0) const {
      if constexpr (is_sparse()) {
        return this->offset_of_warp(idx0);
      } else {
        return offset_impl<0>(idx0);
      }
    }
  public:
#endif // HAVE_DEVICE_ARCH

    SCOPE std::array<Slice, ndim()> slices() const {
      std::array<Slice, ndim()> res;
      for (int d = 0; d < ndim(); ++d) {
        res[d] = Slice(0, m_dims[d]);
      }
      return res;
    }

    /// Fill with scalar
    /// Device: assumes this operation is called by all threads in a block, synchronizes
    /// Host: assumes this operation is called by a single CPU thread
    SCOPE TensorView& operator=(const value_type& value) requires(!std::is_const_v<T>) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #3");
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = value; });
      return *this;
    }

    /// Scale by scalar
    /// Device: assumes this operation is called by all threads in a block, synchronizes
    /// Host: assumes this operation is called by a single CPU thread
    SCOPE TensorView& operator*=(const value_type& value) requires(!std::is_const_v<T>) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #4");
      foreach_idx(*this, [&](size_type i){ this->operator[](i) *= value; });
      return *this;
    }

    /// Add another tensor
    /// Device: assumes this operation is called by all threads in a block, synchronizes
    /// Host: assumes this operation is called by a single CPU thread
    SCOPE TensorView& operator+=(const concepts::DenseTensorView<NDIM> auto& value) requires(!std::is_const_v<T>) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #5");
      foreach_idx(*this, [&](size_type i){ this->operator[](i) += value[i]; });
      return *this;
    }


    /// Copy into patch
    /// Device: assumes this operation is called by all threads in a block, synchronizes
    /// Host: assumes this operation is called by a single CPU thread
    ///
    /// Constrained to exclude the case where `other`'s value_type is
    /// IDENTICAL to `T` (modulo the top-level cv-qualification difference a
    /// forwarding reference can't itself remove) -- that case is handled by
    /// either the non-template `operator=(const TensorView&)` above (lvalue,
    /// exact type match) or the rvalue-ref move-assignments above
    /// (rvalue, T matches, Dims may differ). This operator's actual job is
    /// value-copying from a source whose value_type DIFFERS from T (e.g.
    /// `const double` into `double`), which neither of those two can do
    /// (exact-copy needs a full type match; move-assign's own
    /// static_assert(is_same_v<U,T>) requires it too).
    ///
    /// This exclusion is load-bearing, not stylistic: once the Dims
    /// templating gave TensorView an extra template parameter, nvcc's EDG
    /// front end started ranking this constrained abbreviated-auto-style
    /// template ABOVE both of those same-T candidates whenever it was ALSO
    /// viable (e.g. for an exact-type rvalue) -- so a rebind like
    /// `s = DenseTensorView<T,NDIM>(ptr, dims);` (meant to move-assign a
    /// fresh pointer into a freshly-SHARED, not-yet-bound `s`) was instead
    /// being value-copied through THIS operator, into whatever garbage
    /// pointer `s` already held -- hence "non-const call with nullptr"
    /// throws (or, worse, silent corruption when the garbage pointer looked
    /// non-null). Excluding same-T sources removes the ambiguity outright
    /// rather than relying on nvcc to rank T&& over const T& correctly when
    /// a constrained template is also a candidate. Verified against the
    /// full set of call sites across mra/kernels/*.h by temporarily
    /// disabling this operator and confirming every remaining compile error
    /// was a genuine value_type mismatch (const vs non-const T) -- none was
    /// a same-T rebind.
    template<typename OtherT>
    requires(!std::is_const_v<T> && concepts::DenseTensorView<std::remove_reference_t<OtherT>, NDIM>
             && !std::is_same_v<typename std::remove_reference_t<OtherT>::value_type, T>)
    SCOPE TensorView& operator=(OtherT&& other) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #7");
      if (other.data() == nullptr) {
        foreach_idx(*this, [&](size_type i){ this->operator[](i) = value_type{}; });
      } else {
        foreach_idx(*this, [&](size_type i){ this->operator[](i) = other[i]; });
      }
      return *this;
    }

    /**
     * Returns the underlying storage pointer. This pointer should not
     * be used directly except for low-level operations as the storage may contain
     * sparsity information. Use the sparsity base class data() methods instead.
     */
    SCOPE value_type* storage() {
      return m_ptr;
    }

    SCOPE const value_type* storage() const {
      return m_ptr;
    }

    /**
     * The storage pointer itself, for code that makes a view before its storage has a
     * device address and sets the address later, in place (see detail::PackedMemberBuilder).
     * Assigning a view instead would copy values, see operator=.
     */
    SCOPE value_type*& storage_ref() {
      return m_ptr;
    }


    /// Copy into patch
    /// Device: assumes this operation is called by all threads in a block, synchronizes
    /// Host: assumes this operation is called by a single CPU thread
    template<typename TensorViewT>
    SCOPE TensorView& operator=(const TensorSlice<TensorViewT>& other) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #8");
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = other[i]; });
      return *this;
    }

    SCOPE void reduce_rank(const T& eps) {return;}

    SCOPE TensorSlice<TensorView> operator()(const std::array<Slice, NDIM>& slices) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #9");
      return TensorSlice<TensorView>(*this, slices);
    }

    SCOPE TensorSlice<TensorView> get_slice(const std::array<Slice, NDIM>& slices) {
      if (this->data() == nullptr) THROW("TensorView: non-const call with nullptr #10");
      return TensorSlice<TensorView>(*this, slices);
    }


    template<Dimension ndimactive>
    struct iterator : public detail::base_tensor_iterator<TensorView,ndimactive> {
      iterator (size_type count, TensorView& t)
      : detail::base_tensor_iterator<TensorView,ndimactive>(count, t)
      { }
      auto& operator*() { return this->t.data()[this->count]; }
      iterator& operator++() {this->inc(); return *this;}
      bool operator!=(const iterator& other) {return this->count != other.count;}
      bool operator==(const iterator& other) {return this->count == other.count;}
    };

    template<Dimension ndimactive>
    struct const_iterator : public detail::base_tensor_iterator<TensorView,ndimactive> {
      const_iterator (size_type count, const TensorView& t)
      : detail::base_tensor_iterator<TensorView,ndimactive>(count, t)
      { }
      value_type operator*() const { return this->t.data()[this->count]; }
      const_iterator& operator++() {this->inc(); return *this;}
      bool operator!=(const const_iterator& other) {return this->count != other.count;}
      bool operator==(const const_iterator& other) {return this->count == other.count;}
    };


    /// Start for forward iteration through elements in row-major order --- this is convenient but not efficient
    iterator<ndim()> begin() {return iterator<ndim()>(0, *this);}

    /// End for forward iteration through elements in row-major order --- this is convenient but not efficient
    const iterator<ndim()> end() { return iterator<ndim()>(size(), *this); }

    /// Start for forward iteration through elements in row-major order --- this is convenient but not efficient
    const_iterator<ndim()> begin() const { return const_iterator<ndim()>(0, *this); }

    /// End for forward iteration through elements in row-major order --- this is convenient but not efficient
    const const_iterator<ndim()> end() const { return const_iterator<ndim()>(size(), *this); }

    SCOPE TensorIterator<TensorView> unary_iterator(IterLevel iterlevel, ssize_type jdim = TensorIterator<TensorView>::default_jdim) {
      return {this, iterlevel, jdim};
    }

    SCOPE TensorIterator<const TensorView> unary_iterator(IterLevel iterlevel, ssize_type jdim = TensorIterator<TensorView>::default_jdim) const {
      return {this, iterlevel, jdim};
    }

    SCOPE TensorIterator<TensorView> unary_iterator(IterLevel iterlevel, bool fusedim, ssize_type jdim = TensorIterator<TensorView>::default_jdim) {
      return {this, iterlevel, jdim};
    }

    SCOPE TensorIterator<const TensorView> unary_iterator(IterLevel iterlevel, bool fusedim, ssize_type jdim = TensorIterator<TensorView>::default_jdim) const {
      return {this, iterlevel, jdim};
    }

  private:
    T *m_ptr; // may be const or non-const
    dims_type m_dims;
  };

  template<concepts::TensorView TV>
  template<typename U>
  requires concepts::DenseTensorView<U, TV::ndim()>
  SCOPE TensorSlice<TV>& TensorSlice<TV>::operator=(const U& view)
  {
    if (view.data() == nullptr) {
      // source is a dummy/empty view (e.g. a zero child block) -- write zero
      // instead of dereferencing its null storage.
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = value_type{}; });
    } else {
      foreach_idx(*this, [&](size_type i){ this->operator[](i) = view[i]; });
    }
    return *this;
  }

  template<typename TensorT>
  requires(concepts::TensorView<TensorT>)
  SCOPE auto make_ct_tensorview_from(TensorT&& t, auto... dims) {
    using T = std::remove_reference_t<decltype(t)>;
    using value_type = typename T::value_type;
    using dims_type = decltype(make_dims<T::ndim()>(dims...));
    // sanity check that the provided dimensions match the tensor dimensions
    if (!t.empty()) {
      [[maybe_unused]]
      int i = 0; // used only in the assert below
      std::apply([&](auto&&... args) {
        MRA_ASSERT(((t.dim(i++) == args)&&...) && "make_ct_tensorview_from: provided dimensions do not match tensor dimensions");
      }, std::make_tuple(dims...));
    }
    return TensorView<value_type, T::ndim(), DenseViewBase, dims_type>(t.data(), make_dims<T::ndim()>(dims...));
  }

  /**
   * view(idx0), computed cooperatively by the calling warp on the device (see
   * TensorView::at_warp: all existing lanes of the warp call it and get the view),
   * serially on the host.
   */
  template<typename V>
#if defined(HAVE_DEVICE_ARCH)
  DEVSCOPE auto view_at_warp(V& view, size_type idx0) { return view.at_warp(idx0); }
#else
  SCOPE auto view_at_warp(V& view, size_type idx0) { return view(idx0); }
#endif

} // namespace mra

#endif // MRA_TENSORVIEW_H
