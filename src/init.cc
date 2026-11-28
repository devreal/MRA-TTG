
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <madness/mra/mra.h>
#include <madness/world/world.h>
#include <madness/mra/operator.h>
#include <ttg.h>

#include "mra/misc/init.h"
#include "mra/misc/platform.h"
#include "mra/misc/gl.h"
#include "mra/misc/allocator.h"

namespace mra {

#if !defined(MRA_ENABLE_HOST) && defined(MRA_HAVE_SCRATCH_ALLOCATOR)
  namespace {
    /// the pinned memory pool's first block, in GB (MRA_TTG_PINNED_POOL_GB, 0: none)
    constexpr std::size_t pinned_pool_initial_gb_default = 16;

    /**
     * Pins the first block of the pinned memory pool on a thread of its own, while the
     * application starts up (a host-side initial guess, typically). The pool grows in blocks of
     * 4 GB otherwise, each pinned when a graph first needs it, which stalls the graph for seconds
     * (cudaMallocHost: ~2.5 s for 4 GB) under the lock all pinned allocations share. The pool
     * never releases its blocks, so the block stays for the graphs to use. A graph allocating
     * pinned memory before the block is pinned waits for it (the same lock).
     */
    void prime_pinned_pool() {
      std::size_t gb = pinned_pool_initial_gb_default;
      if (const char* s = std::getenv("MRA_TTG_PINNED_POOL_GB"); s != nullptr && *s != '\0')
        gb = std::stoul(s);
      if (gb == 0) return;
      auto thread = std::make_shared<std::thread>([bytes = gb << 30]() {
        ttg::detail::pinned_pool_upstream upstream;
        if (void* p = upstream.allocate(bytes); p != nullptr) upstream.deallocate(p, bytes);
      });
      detail::at_finalize([thread]() { if (thread->joinable()) thread->join(); });
    }
  } // namespace
#endif // MRA_ENABLE_HOST

  void initialize(int& argc, char **& argv, int ncores) {
    // PaRSEC's device memory zone allocator hands out multiples of its block size (512 KB by
    // default), which wastes most of a block on the many small allocations of the MRA-TTG
    // graphs (tree nodes, norms, sparsity bytes): 4 KB blocks, unless set in the environment
    setenv("PARSEC_MCA_device_cuda_memory_block_size", "4096", /* overwrite = */ 0);
    ttg::initialize(argc, argv, ncores);

    mra::GLinitialize();

  /* initialize MADNESS PaRSEC backend with the same PaRSEC context */

#if defined(TTG_PARSEC_IMPORTED)
    madness::ParsecRuntime::initialize_with_existing_context(ttg::default_execution_context().impl().context());
#endif // TTG_PARSEC_IMPORTED
    madness::initialize(argc, argv, /* nthread = */ 1, /* quiet = */ true);
    madness::World& world = madness::World::get_default();
    madness::startup(world, argc, argv, false);

#if !defined(MRA_ENABLE_HOST) && defined(MRA_HAVE_SCRATCH_ALLOCATOR)
    // adjust the pinned memory allocator through TTG's environment settings
    ttg::Env::initialize(1UL<<32, 1UL<<40);
    prime_pinned_pool();
#endif // MRA_ENABLE_HOST
  }


  void finalize() {
    madness::finalize();
    detail::run_finalize_hooks();
    ttg::finalize();
  }




} // namespace mra