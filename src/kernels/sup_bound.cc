#include "mra/kernels/sup_bound.h"

namespace mra {

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
  /* The instantiation the tasks (mra/tasks/sup_bound.h) use, which translation units compiled
   * without nvcc/hipcc link against: see MRA_HAVE_KERNEL_DEFINITIONS in mra/misc/platform.h. */
  template void submit_sup_bound_kernel<
      3,
      SparseTensorView<double, 4>,
      DenseTensorView<double, 1>>(
    SparseTensorView<double, 4> const&&,
    size_type,
    DenseTensorView<double, 1>&&,
    ttg::device::Stream);
#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra
