#include "mra/kernels/fcoeffs.h"
#include "mra/kernels/project_2level.h"
#include "mra/functors/cartesian_gaussian.h"
#include "mra/functors/molecular_potential.h"
#include "mra/functors/guess_density.h"

namespace mra {

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
  /* The projection of the functors the library provides for code compiled without
   * nvcc/hipcc (see MRA_HAVE_KERNEL_DEFINITIONS in mra/misc/platform.h): the kernel
   * evaluates the functor, so each functor type needs its own instantiation. */
#define MRA_INSTANTIATE_FCOEFFS(Fn)                       \
  template void submit_fcoeffs_kernel<                    \
      Fn,                                                 \
      double,                                             \
      3,                                                  \
      DenseTensorView<double, 2>,                         \
      DenseTensorView<double, 2>,                         \
      SparseTensorView<double, 4>>(                       \
    Domain<3> const&,                                     \
    double const*,                                        \
    DenseTensorView<Fn, 1> const&,                        \
    Key<3> const&,                                        \
    size_type,                                            \
    double*,                                              \
    DenseTensorView<double, 2> const&,                    \
    DenseTensorView<double, 2> const&,                    \
    SparseTensorView<double, 4>&,                         \
    double,                                               \
    double,                                               \
    DenseTensorView<LeafStatus, 1> const&,                \
    DenseTensorView<LeafStatus, 1>&,                      \
    size_type,                                            \
    double const*,                                        \
    ttg::device::Stream);

#ifndef MRA_ENABLE_HOST
#define MRA_INSTANTIATE_FCOEFFS_BATCHED(Fn)               \
  template void detail::launch_fcoeffs_kernel_batched<    \
      Fn,                                                 \
      double,                                             \
      3>(                                                 \
    detail::FcoeffsBatchArg<Fn, double, 3>*,              \
    size_type const*,                                     \
    size_type,                                            \
    size_type,                                            \
    Domain<3> const&,                                     \
    double const*,                                        \
    DenseTensorView<double, 2> const&,                    \
    DenseTensorView<double, 2> const&,                    \
    size_type,                                            \
    double,                                               \
    double const*,                                        \
    ttg::device::Stream);                                 \
  template void detail::launch_project2_batched<Fn, double, 3>( \
    detail::GroupedBatchPool<detail::Project2Arg<Fn, double, 3>>&, \
    detail::GroupedBatchPool<detail::Project2Arg<Fn, double, 3>>::slot_t&, \
    size_type,                                            \
    size_type,                                            \
    Domain<3> const&,                                     \
    double const*,                                        \
    DenseTensorView<double, 2> const&,                    \
    DenseTensorView<double, 2> const&,                    \
    size_type,                                            \
    double,                                               \
    double const*,                                        \
    ttg::device::Stream);
#else
#define MRA_INSTANTIATE_FCOEFFS_BATCHED(Fn)
#endif // !MRA_ENABLE_HOST

  MRA_INSTANTIATE_FCOEFFS(CartesianGaussian<double>)
  MRA_INSTANTIATE_FCOEFFS(MolecularPotential<double>)
  MRA_INSTANTIATE_FCOEFFS(GuessDensity<double>)
  MRA_INSTANTIATE_FCOEFFS_BATCHED(CartesianGaussian<double>)
  MRA_INSTANTIATE_FCOEFFS_BATCHED(MolecularPotential<double>)
  MRA_INSTANTIATE_FCOEFFS_BATCHED(GuessDensity<double>)

#undef MRA_INSTANTIATE_FCOEFFS_BATCHED

#undef MRA_INSTANTIATE_FCOEFFS
#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra
