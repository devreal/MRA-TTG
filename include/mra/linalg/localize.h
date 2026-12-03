#ifndef MRA_LINALG_LOCALIZE_H
#define MRA_LINALG_LOCALIZE_H

#include <functional>

namespace mra::linalg {

  /// what localize_new_device did
  struct LocalizeNewStats {
    int iterations = 0;  ///< the iterations run (the last one found the gradient converged)
    double W = 0.0;      ///< the objective at the end
    double maxg = 0.0;   ///< the largest gradient element at the end
  };

  /**
   * The optimization of MADNESS's "new" orbital localization (Localizer::localize_new) on the
   * device (CUDA, cuBLAS): the orthogonal U (nmo x nmo) maximizing
   *
   *   W(U) = sum_i sum_a Q_ia^2,   Q_ia = sum_{mu in block a} C'_{i mu}^2,   C' = U^T C,
   *
   * by the same conjugate-gradient steps along the antisymmetric gradient with a quadratic
   * line search and matrix exponentials (Taylor series with scaling and squaring), as the host
   * code. The gradient g_ij = -sum_a Q_ija (Q_ia - Q_ja), Q_ija = sum_{mu in a} C_{i mu} C_{j mu},
   * is formed with two GEMMs: g = M^T - M, M = A C^T, A_{i mu} = C_{i mu} Q_{i a(mu)}.
   *
   * @param nmo, nao   the dimensions of C
   * @param C          nmo x nao, row major (the coefficients in the localization basis)
   * @param block      nao entries: the block a each basis function belongs to, 0..nblocks-1
   * @param nblocks    the number of blocks
   * @param thresh     the convergence threshold of the largest gradient element
   * @param maxiter    the most iterations
   * @param g0         nmo x nmo row major, added to the gradient in the first iteration (the
   *                   host's random perturbation), or nullptr
   * @param random     fills n values with random numbers: the start vectors of the power
   *                   iteration that estimates the norm of each exponentiated matrix (the host
   *                   code draws them from its random generator)
   * @param U          out: nmo x nmo row major
   * @param print      print each iteration as the host code does
   */
  LocalizeNewStats localize_new_device(int nmo, int nao, const double* C, const int* block, int nblocks,
                                       double thresh, int maxiter, const double* g0,
                                       const std::function<void(double*, int)>& random, double* U,
                                       bool print = false);

} // namespace mra::linalg

#endif // MRA_LINALG_LOCALIZE_H
