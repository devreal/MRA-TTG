#ifndef MRA_KERNELS_SUP_BOUND_H
#define MRA_KERNELS_SUP_BOUND_H

#include <cmath>

#include "mra/misc/platform.h"
#include "mra/misc/types.h"
#include "mra/misc/key.h"
#include "mra/ops/functions.h"
#include "mra/tensor/tensorview.h"

/**
 * The weighted sums behind a bound on the largest magnitude of a function inside a box, from its
 * scaling coefficients there (cf. madness/mra/supbound.h): the normalized Legendre scaling
 * functions phi_i(t) = sqrt(2i+1) P_i(2t-1) peak at sqrt(2i+1) on the box faces, so
 *
 *     sup_box |f| <= 2^{NDIM n/2} V^{-1/2} sum_i |c_i| prod_d sqrt(2 i_d + 1)
 *
 * at level n in a cell of volume V. The kernel computes the sum; the caller applies the factor.
 */

namespace mra {
  namespace detail {

    /** sum_i |c_i| prod_d sqrt(2 i_d + 1) over the K^NDIM coefficients of function pos (0 if zero) */
    template <typename T, Dimension NDIM>
    DEVSCOPE void sup_bound_process_one(
      const concepts::TensorView<NDIM+1> auto& node,
      concepts::TensorView<1> auto& result,
      size_type pos)
    {
      using accumulatorT = accumulator_type_t<T>;
      SHARED DenseTensorView<const T, NDIM> c;
      if (node.is_zero(pos)) {
        if (is_team_lead()) {
          result[pos] = T(0);
        }
        return;
      }
      if (is_team_lead()) {
        c = node(pos);
      }
      SYNCTHREADS();
      const size_type K = c.dim(0);
      accumulatorT s = 0.0;
      foreach_idx(c, [&](size_type i) mutable {
        /* the weight of the linear (row-major) index i: its digits in base K are i_d */
        size_type rest = i;
        accumulatorT w = 1.0;
        for (Dimension d = 0; d < NDIM; ++d) {
          w *= accumulatorT(2 * (rest % K) + 1);
          rest /= K;
        }
        s += std::abs(accumulatorT(c[i])) * std::sqrt(w);
      });
#ifdef HAVE_DEVICE_ARCH
      __shared__ accumulatorT sum;
#else
      accumulatorT sum;
#endif
      detail::reduce_block(s, &sum, std::min(c.size(), static_cast<size_type>(block_size())));
      SYNCTHREADS();
      if (is_team_lead()) {
        result[pos] = T(sum);
      }
      SYNCTHREADS(); // the next position reuses c and sum
    }

    template <Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void sup_bound_kernel(
      const concepts::TensorView<NDIM+1> auto node,
      concepts::TensorView<1> auto result,
      size_type N)
    {
      using T = typename std::remove_reference_t<decltype(node)>::value_type;
      for (size_type pos = blockIdx.x; pos < N; pos += gridDim.x) {
        sup_bound_process_one<T, NDIM>(node, result, pos);
      }
    }
  } // namespace detail

  /**
   * For each of the N functions of a reconstructed node (`in`, K^NDIM scaling coefficients per
   * function), result[i] = sum_j |c_ij| prod_d sqrt(2 j_d + 1), 0 for a zero function.
   */
  template <Dimension NDIM>
  void submit_sup_bound_kernel(
    const concepts::TensorView<NDIM+1> auto&& in,
    size_type N,
    concepts::TensorView<1> auto&& result,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    CALL_KERNEL((detail::sup_bound_kernel<NDIM>), N, MAX_THREADS_PER_BLOCK, 0, stream, (in, result, N));
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

} // namespace mra

#endif // MRA_KERNELS_SUP_BOUND_H
