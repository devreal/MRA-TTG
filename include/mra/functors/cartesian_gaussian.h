#ifndef MRA_FUNCTORS_CARTESIAN_GAUSSIAN_H
#define MRA_FUNCTORS_CARTESIAN_GAUSSIAN_H

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensorview.h"

namespace mra {

  /**
   * A contracted Cartesian Gaussian centered at `origin`,
   *
   *   f(r) = x^lx y^ly z^lz sum_p c_p exp(-a_p |r - origin|^2),   (x, y, z) = r - origin,
   *
   * as an atomic basis function of quantum chemistry (cf. MADNESS's AtomicBasisFunction):
   * the radial part is zero beyond rsqmax, a primitive is dropped where a_p r^2 exceeds
   * log(1e12), and the function is zero where the radial part is below 1e-12.
   *
   * Refinement follows MADNESS's projection of such a functor: the tree is uniform down to
   * the initial level, and a box within one box width of the center (its special point) is
   * refined down to the special level (see must_refine and mra::make_project).
   */
  template <typename T>
  class CartesianGaussian {
  public:
    /// the most primitives a contraction may have
    static constexpr int max_primitives = 16;

  private:
    Coordinate<T,3> m_origin;
    int m_l[3] = {0, 0, 0};
    int m_nprim = 0;
    T m_expnt[max_primitives] = {};
    T m_coeff[max_primitives] = {};
    T m_rsqmax = 0;
    T m_rmax = 0;
    Level m_initial_level = 2;
    Level m_special_level = 3;

  public:
    /* default construction required for ttg::Buffer */
    CartesianGaussian() = default;

    /**
     * nprim primitives (expnt[p], coeff[p]), normalized as the caller wants them;
     * rsqmax: the square of the radius beyond which the function is zero.
     */
    CartesianGaussian(const Coordinate<T,3>& origin, int lx, int ly, int lz,
                      int nprim, const T* expnt, const T* coeff, T rsqmax,
                      Level initial_level, Level special_level)
    : m_origin(origin)
    , m_nprim(nprim)
    , m_rsqmax(rsqmax)
    , m_rmax(std::sqrt(rsqmax))
    , m_initial_level(initial_level)
    , m_special_level(special_level)
    {
      if (nprim < 1 || nprim > max_primitives) {
        throw std::invalid_argument("CartesianGaussian: between 1 and max_primitives primitives");
      }
      m_l[0] = lx; m_l[1] = ly; m_l[2] = lz;
      for (int p = 0; p < nprim; ++p) {
        m_expnt[p] = expnt[p];
        m_coeff[p] = coeff[p];
      }
    }

    CartesianGaussian(const CartesianGaussian&) = default;
    CartesianGaussian(CartesianGaussian&&) = default;
    CartesianGaussian& operator=(const CartesianGaussian&) = default;
    CartesianGaussian& operator=(CartesianGaussian&&) = default;

    /// the value at one point
    SCOPE T value(T px, T py, T pz) const {
      const T x = px - m_origin[0], y = py - m_origin[1], z = pz - m_origin[2];
      const T rsq = x*x + y*y + z*z;
      if (rsq > m_rsqmax) return T(0);
      T R = 0;
      for (int p = 0; p < m_nprim; ++p) {
        const T ersq = m_expnt[p]*rsq;
        if (ersq < T(27.6)) R += m_coeff[p]*std::exp(-ersq);   // 27.6 = log(1e12)
      }
      if (std::abs(R) < T(1e-12)) return T(0);
      T a = R;
      for (int i = 0; i < m_l[0]; ++i) a *= x;
      for (int i = 0; i < m_l[1]; ++i) a *= y;
      for (int i = 0; i < m_l[2]; ++i) a *= z;
      return a;
    }

    /**
     * Evaluate the function at the N points x (3 x N) into values, with the threads of the block
     */
    SCOPE void operator()(const concepts::TensorView<2> auto& x, T* values, size_type N) const {
      assert(x.dim(0) == 3);
      assert(x.dim(1) == N);
      for (size_type i = thread_id(); i < N; i += block_size()) {
        values[i] = value(x(0,i), x(1,i), x(2,i));
      }
      SYNCTHREADS();
    }

    SCOPE Level initial_level() const {
      return m_initial_level;
    }

    SCOPE Level special_level() const {
      return m_special_level;
    }

    SCOPE const Coordinate<T,3>& origin() const {
      return m_origin;
    }

    /// zero in the box: the box lies beyond rmax of the center
    SCOPE bool is_negligible(const std::pair<Coordinate<T,3>,Coordinate<T,3>>& box, T /*thresh*/) const {
      T rsq = 0;
      for (Dimension d = 0; d < 3; ++d) {
        // distance from the center to the box along d
        T dist = 0;
        if (m_origin[d] < box.first[d]) dist = box.first[d] - m_origin[d];
        else if (m_origin[d] > box.second[d]) dist = m_origin[d] - box.second[d];
        rsq += dist*dist;
      }
      return rsq > m_rsqmax;
    }

    /**
     * The box (at level n) must be refined regardless of its coefficients: as MADNESS does for
     * the special points of a functor, below the special level for a box that is within one
     * box width of the center in every dimension (Key::is_neighbor_of).
     */
    SCOPE bool must_refine(const std::pair<Coordinate<T,3>,Coordinate<T,3>>& box, Level n) const {
      if (n >= m_special_level) return false;
      for (Dimension d = 0; d < 3; ++d) {
        const T w = box.second[d] - box.first[d];
        const T tol = T(8)*std::numeric_limits<T>::epsilon()*w;
        if (m_origin[d] < box.first[d] - w - tol || m_origin[d] > box.second[d] + w + tol) return false;
      }
      return true;
    }
  };

} // namespace mra

#endif // MRA_FUNCTORS_CARTESIAN_GAUSSIAN_H
