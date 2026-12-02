#ifndef MRA_FUNCTORS_GUESS_DENSITY_H
#define MRA_FUNCTORS_GUESS_DENSITY_H

#include <cassert>
#include <cmath>
#include <limits>

#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensorview.h"

namespace mra {

  /**
   * A superposition of atomic densities, each a quadratic form of the atom's contracted
   * Cartesian Gaussians,
   *
   *   rho(r) = sum_a sum_ij D^a_ij phi^a_i(r - R_a) phi^a_j(r - R_a),
   *
   * as MADNESS's AtomicBasisSet::eval_guess_density (the atomic guess density): an atom
   * contributes nothing beyond the largest range of its shells, a shell's radial part is zero
   * beyond its range and where it is below 1e-12, a primitive is dropped where a_p r^2 exceeds
   * log(1e12). The functions of a shell of angular momentum l are x^i y^j z^(l-i-j) for
   * i = l..0, j = l-i..0, in that order (as ContractedGaussianShell::eval).
   *
   * The atoms and their bases are data passed to mra::make_project next to the functor (one
   * array for the set), all values of type T:
   *
   *   [0, atom_record*natoms)  per atom: x, y, z, the square of its range, the offset of its
   *                            basis (below) in the data
   *   at a basis's offset:     nbf, nshell, then per shell: l, nprim, the square of its range,
   *                            nprim exponents, nprim coefficients; then the density matrix
   *                            (nbf x nbf, row major)
   *
   * Atoms with the same basis share it. A basis has at most max_nbf functions.
   *
   * Refinement follows MADNESS's projection of a functor with the nuclei as special points
   * (see mra::MolecularPotential).
   */
  template <typename T>
  class GuessDensity {
  public:
    /// the values per atom at the start of the data
    static constexpr int atom_record = 5;
    /// the most basis functions of an atom
    static constexpr int max_nbf = 64;

  private:
    int m_natoms = 0;
    Level m_initial_level = 2;
    Level m_special_level = 6;

    /// the shell's functions at (x, y, z) relative to the atom into bf; returns their number
    static SCOPE int eval_shell(const T* sh, T rsq, T x, T y, T z, T* bf) {
      const int l = int(sh[0]), nprim = int(sh[1]);
      const int nbf = (l+1)*(l+2)/2;
      T R = 0;
      if (rsq <= sh[2]) {
        const T* e = &sh[3];
        const T* c = &sh[3+nprim];
        for (int p = 0; p < nprim; ++p) {
          const T ersq = e[p]*rsq;
          if (ersq < T(27.6)) R += c[p]*std::exp(-ersq); // 27.6 = log(1e12)
        }
      }
      if (std::abs(R) < T(1e-12)) {
        for (int i = 0; i < nbf; ++i) bf[i] = 0;
        return nbf;
      }
      int n = 0;
      for (int i = l; i >= 0; --i) {
        for (int j = l - i; j >= 0; --j) {
          T a = R;
          for (int k = 0; k < i; ++k) a *= x;
          for (int k = 0; k < j; ++k) a *= y;
          for (int k = 0; k < l-i-j; ++k) a *= z;
          bf[n++] = a;
        }
      }
      return nbf;
    }

  public:
    /* default construction required for ttg::Buffer */
    GuessDensity() = default;

    GuessDensity(int natoms, Level initial_level, Level special_level)
    : m_natoms(natoms)
    , m_initial_level(initial_level)
    , m_special_level(special_level)
    { }

    GuessDensity(const GuessDensity&) = default;
    GuessDensity(GuessDensity&&) = default;
    GuessDensity& operator=(const GuessDensity&) = default;
    GuessDensity& operator=(GuessDensity&&) = default;

    /// the value at one point, with the atoms and bases in data
    SCOPE T value(T px, T py, T pz, const T* data) const {
      T sum = 0;
      T bf[max_nbf];
      for (int a = 0; a < m_natoms; ++a) {
        const T* at = &data[a*atom_record];
        const T x = px - at[0], y = py - at[1], z = pz - at[2];
        const T rsq = x*x + y*y + z*z;
        if (rsq > at[3]) continue;
        const T* basis = &data[size_type(at[4])];
        const int nbf = int(basis[0]), nshell = int(basis[1]);
        const T* sh = &basis[2];
        int n = 0;
        for (int s = 0; s < nshell; ++s) {
          n += eval_shell(sh, rsq, x, y, z, &bf[n]);
          sh += 3 + 2*int(sh[1]);
        }
        const T* d = sh; // the density matrix follows the shells
        for (int i = 0; i < nbf; ++i, d += nbf) {
          if (bf[i] == T(0)) continue;
          T sumj = 0;
          for (int j = 0; j < nbf; ++j) sumj += d[j]*bf[j];
          sum += bf[i]*sumj;
        }
      }
      return sum;
    }

    /**
     * Evaluate the function at the N points x (3 x N) into values, with the threads of the
     * block; data: the atoms and bases, in the memory the kernel runs in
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
     * (Key::is_neighbor_of, as MADNESS treats special points). data: on the host.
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

#endif // MRA_FUNCTORS_GUESS_DENSITY_H
