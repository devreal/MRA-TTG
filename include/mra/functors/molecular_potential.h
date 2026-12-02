#ifndef MRA_FUNCTORS_MOLECULAR_POTENTIAL_H
#define MRA_FUNCTORS_MOLECULAR_POTENTIAL_H

#include <cassert>
#include <cmath>
#include <limits>

#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensorview.h"

namespace mra {

  /**
   * The smoothed nuclear attraction potential of a molecule in a uniform electric field,
   *
   *   V(r) = - sum_a q_a c_a u(c_a |r - R_a|) + field . r,
   *
   * as MADNESS's Molecule::nuclear_attraction_potential: c_a is the reciprocal of atom a's
   * smoothing radius and u(s) = erf(s)/s + exp(-s^2)/sqrt(pi) (1/s beyond s = 7), the potential
   * of a Gaussian charge (cf. madness::smoothed_potential, which evaluates the same function
   * piecewise to a few epsilon).
   *
   * The atoms are not part of the functor, which is copied into every function set, but data
   * passed to mra::make_project next to it (one data array for the set), atoms_per_record
   * values per atom: x, y, z, q, c. The functor takes the data where it is used: evaluation on
   * the device (operator() with the data's device pointer) and must_refine on the host.
   *
   * Refinement follows MADNESS's projection of a functor with the nuclei as special points: the
   * tree is uniform down to the initial level, and a box within one box width of a nucleus is
   * refined down to the special level.
   */
  template <typename T>
  class MolecularPotential {
  public:
    /// the values per atom in the data: x, y, z, q, c (reciprocal smoothing radius)
    static constexpr int atom_record = 5;

  private:
    int m_natoms = 0;
    T m_field[3] = {0, 0, 0};
    Level m_initial_level = 2;
    Level m_special_level = 6;

  public:
    /* default construction required for ttg::Buffer */
    MolecularPotential() = default;

    MolecularPotential(int natoms, const T field[3], Level initial_level, Level special_level)
    : m_natoms(natoms)
    , m_initial_level(initial_level)
    , m_special_level(special_level)
    {
      for (int d = 0; d < 3; ++d) m_field[d] = field[d];
    }

    MolecularPotential(const MolecularPotential&) = default;
    MolecularPotential(MolecularPotential&&) = default;
    MolecularPotential& operator=(const MolecularPotential&) = default;
    MolecularPotential& operator=(MolecularPotential&&) = default;

    /// the number of values of the data: atom_record per atom
    size_type data_size() const {
      return size_type(m_natoms)*atom_record;
    }

    /// u(s), the potential of a unit Gaussian charge of unit width at distance s
    static SCOPE T smoothed_potential(T s) {
      if (s > T(7)) return T(1)/s;
      if (s > T(1e-2)) {
        constexpr T one_over_sqrtpi = T(0.56418958354775628695);
        return std::erf(s)/s + std::exp(-s*s)*one_over_sqrtpi;
      }
      // Taylor series about 0 (as madness::smoothed_potential's reference implementation)
      const T ssq = s*s;
      return T(1.6925687506432689) + (T(-.94031597257959385) + (T(.39493270848342941)
             - T(.12089776790309064)*ssq)*ssq)*ssq;
    }

    /// the value at one point, with the atoms in data
    SCOPE T value(T px, T py, T pz, const T* data) const {
      T sum = 0;
      for (int a = 0; a < m_natoms; ++a) {
        const T* at = &data[a*atom_record];
        const T x = px - at[0], y = py - at[1], z = pz - at[2];
        const T r = std::sqrt(x*x + y*y + z*z);
        sum -= at[3]*smoothed_potential(r*at[4])*at[4];
      }
      return sum + m_field[0]*px + m_field[1]*py + m_field[2]*pz;
    }

    /**
     * Evaluate the function at the N points x (3 x N) into values, with the threads of the
     * block; data: the atoms, in the memory the kernel runs in
     */
    SCOPE void operator()(const concepts::TensorView<2> auto& x, T* values, size_type N, const T* data) const {
      assert(x.dim(0) == 3);
      assert(x.dim(1) == N);
      for (size_type i = thread_id(); i < N; i += block_size()) {
        values[i] = value(x(0,i), x(1,i), x(2,i), data);
      }
      SYNCTHREADS();
    }

    SCOPE Level initial_level() const {
      return m_initial_level;
    }

    SCOPE Level special_level() const {
      return m_special_level;
    }

    /**
     * The box (at level n) must be refined regardless of its coefficients: below the special
     * level, if a nucleus is within one box width of it in every dimension
     * (Key::is_neighbor_of, as MADNESS treats special points). data: the atoms, on the host.
     */
    bool must_refine(const std::pair<Coordinate<T,3>,Coordinate<T,3>>& box, Level n, const T* data) const {
      if (n >= m_special_level) return false;
      for (int a = 0; a < m_natoms; ++a) {
        const T* at = &data[a*atom_record];
        bool near = true;
        for (Dimension d = 0; d < 3 && near; ++d) {
          const T w = box.second[d] - box.first[d];
          const T tol = T(8)*std::numeric_limits<T>::epsilon()*w;
          near = !(at[d] < box.first[d] - w - tol || at[d] > box.second[d] + w + tol);
        }
        if (near) return true;
      }
      return false;
    }
  };

} // namespace mra

#endif // MRA_FUNCTORS_MOLECULAR_POTENTIAL_H
