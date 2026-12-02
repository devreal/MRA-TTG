#include "mra/kernels/fcoeffs.h"
#include "mra/functors/cartesian_gaussian.h"

namespace mra {

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
  /* The projection of the functors the library provides for code compiled without
   * nvcc/hipcc (see MRA_HAVE_KERNEL_DEFINITIONS in mra/misc/platform.h): the kernel
   * evaluates the functor, so each functor type needs its own instantiation. */
  template void submit_fcoeffs_kernel<
      CartesianGaussian<double>,
      double,
      3,
      DenseTensorView<double, 2>,
      DenseTensorView<double, 2>,
      SparseTensorView<double, 4>>(
    Domain<3> const&,
    double const*,
    DenseTensorView<CartesianGaussian<double>, 1> const&,
    Key<3> const&,
    size_type,
    double*,
    DenseTensorView<double, 2> const&,
    DenseTensorView<double, 2> const&,
    SparseTensorView<double, 4>&,
    double,
    double,
    DenseTensorView<LeafStatus, 1> const&,
    DenseTensorView<LeafStatus, 1>&,
    size_type,
    ttg::device::Stream);
#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra
