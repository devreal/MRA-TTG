/**
 * Tests of operations on sets of functions against MADNESS:
 *  - make_inner / make_matrix_inner
 *  - make_transform (with and without make_truncate)
 *  - FunctionVector (store, feed with and without keep)
 *  - make_multiply_broadcast
 *  - make_square, and the density sum_i occ_i f_i^2 (square, compress, transform)
 *  - make_square_compressed, make_multiply_compressed (elementwise and broadcast)
 *  - make_derivative, and the kinetic-energy matrix built from it
 *  - make_gradient_compressed, and the kinetic-energy matrix built from it
 *  - make_concat, and a transform over the concatenated set
 *  - batching across instances of compress, concat and matrix_inner sharing a mra::BatchGroup
 *  - make_transform with U computed in the graph from a reduction (matrix_inner)
 *
 * The functions are Gaussians with different centers and exponents so that
 * their trees differ. Every MADNESS function written back by make_vmra_store
 * is also checked for a well-formed tree. Returns non-zero if any check fails.
 */

#include <ttg.h>
#include "mra/mra.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>
#include <madness/mra/mra.h>
#include <madness/world/world.h>

#include <ttg/serialization/backends.h>
#include <ttg/serialization/std/array.h>

#include "mra/vmra/vmra.h"

using T = double;
constexpr mra::Dimension NDIM = 3;
using coord_t = madness::Vector<double, 3>;
using real_function_t = madness::Function<double, 3>;
using vec_t = std::vector<real_function_t>;
using CompressedEdge = ttg::Edge<mra::Key<NDIM>, mra::FunctionsCompressedNode<T, NDIM>>;
using ReconstructedEdge = ttg::Edge<mra::Key<NDIM>, mra::FunctionsReconstructedNode<T, NDIM>>;

static double Length = 6.0;
static int failures = 0;

static void check(bool ok, const std::string& what, double err, double tol) {
  if (ttg::default_execution_context().rank() == 0) {
    std::cout << (ok ? "PASSED " : "FAILED ") << what << ": error " << err << " (tolerance " << tol << ")" << std::endl;
  }
  if (!ok) ++failures;
}

static void check_close(const std::string& what, double err, double scale, double rel_tol = 1e-12) {
  const double tol = rel_tol*std::max(1.0, scale);
  check(err <= tol, what, err, tol);
}

/// exp(-a |r - c|^2)
struct GaussianFunctor : public madness::FunctionFunctorInterface<double, 3> {
  double expnt;
  coord_t center;
  GaussianFunctor(double expnt, coord_t center) : expnt(expnt), center(center) {}
  double operator()(const coord_t& r) const override {
    double rsq = 0.0;
    for (int d = 0; d < 3; ++d) rsq += (r[d] - center[d])*(r[d] - center[d]);
    return std::exp(-expnt*rsq);
  }
};

static real_function_t gaussian(madness::World& world, double expnt, coord_t center) {
  std::shared_ptr<madness::FunctionFunctorInterface<double, 3>> functor = std::make_shared<GaussianFunctor>(expnt, center);
  return madness::FunctionFactory<double, 3>(world).functor(functor);
}

static vec_t gaussians(madness::World& world, const std::vector<std::pair<double, coord_t>>& params) {
  vec_t v;
  for (auto& [expnt, center] : params) v.push_back(gaussian(world, expnt, center));
  return v;
}

static auto make_functions(mra::size_type N) {
  auto pmap = mra::make_procmap<NDIM>(N, 1);
  return mra::make_functionset<mra::Gaussian<T, NDIM>>(pmap.group_manager());
}

/// the tasks of one graph, started at the root key of a single batch
struct Graph {
  ttg::Edge<mra::Key<NDIM>, void> control;
  std::vector<std::unique_ptr<ttg::TTBase>> tts;
  mra::size_type K;
  mra::FunctionData<T, NDIM> functiondata;

  /* free boundary conditions for the derivative, the MADNESS default */
  explicit Graph(mra::size_type K) : K(K), functiondata(K, mra::FunctionData<T, NDIM>::BC_FREE) {}

  void add(auto&& tt) { tts.push_back(std::move(tt)); }

  void execute() {
    auto fns = make_functions(1);
    auto start = mra::make_start(fns, control);
    [[maybe_unused]] bool connected = make_graph_executable(start.get());
    assert(connected);
    if (ttg::default_execution_context().rank() == 0) start->invoke();
    ttg::execute();
    ttg::fence();
  }

  /// MADNESS functions as compressed nodes on `out` (loaded reconstructed, compressed in the graph)
  void load_compressed(vec_t& f, CompressedEdge& out, const std::string& name,
                       const mra::BatchGroup& batch_group = {}) {
    madness::reconstruct(f.front().world(), f);
    ReconstructedEdge reconstructed;
    add(mra::vmra::make_vmra_load(f, control, reconstructed, "load_" + name));
    add(mra::make_compress(make_functions(f.size()), K, false, functiondata, reconstructed, out, "compress_" + name,
                           ttg::Void{}, ttg::Void{}, false, T{}, 0, T{}, batch_group));
  }
};

/// empty functions with the process map of `like`, for make_vmra_store
static vec_t empty_like(const real_function_t& like, std::size_t n) {
  vec_t v(n);
  for (auto& f : v) f.set_impl(like, false);
  return v;
}

static double max_diff_norm(madness::World& world, const vec_t& a, const vec_t& b) {
  auto d = madness::norm2s(world, madness::sub(world, a, b));
  return *std::max_element(d.begin(), d.end());
}

static double max_norm(madness::World& world, const vec_t& a) {
  auto n = madness::norm2s(world, a);
  return *std::max_element(n.begin(), n.end());
}

/**
 * MADNESS tree invariants: an interior node has all children, a leaf none,
 * and every node but the root has a parent. Only checked on a single process.
 */
static void check_well_formed(madness::World& world, const vec_t& v, const std::string& what) {
  if (world.size() != 1) return;
  long bad = 0;
  for (const auto& f : v) {
    const auto& coeffs = f.get_impl()->get_coeffs();
    if (coeffs.size() == 0) ++bad;   // not even a root
    for (auto& [key, node] : coeffs) {
      if (key.level() > 0 && coeffs.find(key.parent()).get() == coeffs.end()) ++bad;
      long present = 0;
      for (madness::KeyChildIterator<3> kit(key); kit; ++kit) {
        if (coeffs.find(kit.key()).get() != coeffs.end()) ++present;
      }
      if (node.has_children() ? present != 8 : present != 0) ++bad;
    }
  }
  check(bad == 0, what + " is a well-formed MADNESS tree", bad, 0);
}

static void test_inner(madness::World& world, mra::size_type K, vec_t& f, vec_t& g, vec_t& h) {
  const mra::size_type N = f.size(), M = g.size();

  /* <f_i|h_i> */
  {
    Graph G(K);
    CompressedEdge fe, he;
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> result_e;
    G.load_compressed(f, fe, "f");
    G.load_compressed(h, he, "h");
    G.add(mra::make_inner<T, NDIM>(make_functions(N), K, fe, he, result_e));
    madness::Tensor<double> result(N);
    G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 1>& r) {
      for (mra::size_type i = 0; i < N; ++i) result(i) = r.current_view().data()[i];
    }, ttg::edges(result_e), ttg::edges(), "sink"));
    G.execute();
    world.gop.sum(result.ptr(), result.size());
    auto ref = madness::inner(world, f, h);
    check_close("inner(f,h)", (result - ref).absmax(), ref.absmax());
  }

  /* <f_i|g_j>, and <f_i|f_j> with one edge into both inputs */
  for (bool same : {false, true}) {
    vec_t& b = same ? f : g;
    const mra::size_type Mb = same ? N : M;
    Graph G(K);
    CompressedEdge fe, ge;
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 2>> result_e;
    G.load_compressed(f, fe, "f");
    if (!same) G.load_compressed(g, ge, "g");
    G.add(mra::make_matrix_inner<T, NDIM>(make_functions(N), make_functions(Mb), K, fe, same ? fe : ge, result_e));
    madness::Tensor<double> result(N, Mb);
    G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 2>& r) {
      const T* data = r.current_view().data();
      for (mra::size_type i = 0; i < N; ++i)
        for (mra::size_type j = 0; j < Mb; ++j) result(i, j) = data[i*Mb + j];
    }, ttg::edges(result_e), ttg::edges(), "sink"));
    G.execute();
    world.gop.sum(result.ptr(), result.size());
    auto ref = madness::matrix_inner(world, f, b);
    check_close(same ? "matrix_inner(f,f)" : "matrix_inner(f,g)", (result - ref).absmax(), ref.absmax());
  }
}

/// U as the device matrix make_transform expects
static auto device_matrix(const madness::Tensor<double>& U) {
  const mra::size_type N = U.dim(0), M = U.dim(1);
  auto Ud = std::make_shared<mra::DenseTensor<T, 2>>(std::array<mra::size_type, 2>{N, M});
  T* p = Ud->buffer().host_ptr();
  for (mra::size_type i = 0; i < N; ++i)
    for (mra::size_type j = 0; j < M; ++j) p[i*M + j] = U(i, j);
  return Ud;
}

static void test_transform(madness::World& world, mra::size_type K, vec_t& f, double thresh) {
  const long N = f.size();
  /* dense square U */
  madness::Tensor<double> Udense(N, N);
  for (long i = 0; i < N; ++i)
    for (long j = 0; j < N; ++j) Udense(i, j) = 1.0/(1.0 + std::abs(i - j));
  /* sparse rectangular U: identity, a column mixing two functions, a zero column */
  madness::Tensor<double> Usparse(N, N + 2);
  for (long i = 0; i < N; ++i) Usparse(i, i) = 1.0;
  Usparse(0, N) = 0.5;
  Usparse(N - 1, N) = -0.5;
  /* selecting the last function: the other rows are zero, and their trees must not be added to
   * the output's (a function's tree would depend on the others in the set) */
  madness::Tensor<double> Uselect(N, 1);
  Uselect(N - 1, 0) = 1.0;

  for (const auto& [name, U] : {std::pair<std::string, madness::Tensor<double>>{"dense", Udense},
                                std::pair<std::string, madness::Tensor<double>>{"sparse", Usparse},
                                std::pair<std::string, madness::Tensor<double>>{"select", Uselect}}) {
    for (bool truncate : {false, true}) {
      const std::string what = "transform " + name + (truncate ? " + truncate" : "");
      const mra::size_type M = U.dim(1);
      Graph G(K);
      CompressedEdge in_e, out_e, trunc_e;
      G.load_compressed(f, in_e, "f");
      auto fns_out = make_functions(M);
      G.add(mra::make_transform<T, NDIM>(make_functions(N), fns_out, K, device_matrix(U), in_e, out_e));
      if (truncate) {
        G.add(mra::make_truncate(fns_out, K, thresh, madness::FunctionDefaults<3>::get_truncate_mode(),
                                 madness::FunctionDefaults<3>::get_cell_min_width(), out_e, trunc_e, "truncate"));
      }
      vec_t result = empty_like(f.front(), M);
      G.add(mra::vmra::make_vmra_store(result, truncate ? trunc_e : out_e, true /* add_leaves */));
      G.execute();

      vec_t ref = madness::transform(world, f, U, 0.0, true);
      if (truncate) madness::truncate(world, ref, thresh);
      madness::compress(world, ref);
      check_close(what, max_diff_norm(world, ref, result), max_norm(world, ref),
                  truncate ? 10*thresh : 1e-12);
      check_well_formed(world, result, what);
      if (name == "select" && !truncate) {
        const double nodes = double(result[0].tree_size()), ref_nodes = double(f[N - 1].tree_size());
        check(nodes == ref_nodes, what + ": the tree of the selected function", nodes - ref_nodes, 0);
      }
    }
  }
}

static void test_function_vector(madness::World& world, mra::size_type K, vec_t& f) {
  const mra::size_type N = f.size();
  auto fns = make_functions(N);
  mra::FunctionVector<T, NDIM> v;

  /* store */
  {
    Graph G(K);
    CompressedEdge e;
    G.load_compressed(f, e, "f");
    G.add(v.make_store(e, N));
    G.execute();
  }
  const bool stored = v.size() == N && (world.size() > 1 || !v.empty());
  check(stored, "FunctionVector store", stored ? 0 : 1, 0);

  /* feed with keep, twice: the vector is unchanged */
  auto ref_norms = madness::norm2s(world, f);
  for (int round = 0; round < 2; ++round) {
    const auto nodes_before = v.num_local_nodes();
    Graph G(K);
    CompressedEdge e;
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> norm_e;
    G.add(v.make_feed(G.control, e, true));
    G.add(mra::make_norm(fns, K, e, norm_e));
    std::vector<double> norms(N, 0.0);
    G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 1>& n) {
      for (mra::size_type i = 0; i < N; ++i) norms[i] = n.current_view().data()[i];
    }, ttg::edges(norm_e), ttg::edges(), "sink"));
    G.execute();
    world.gop.sum(norms.data(), norms.size());
    double err = 0.0;
    for (mra::size_type i = 0; i < N; ++i) err = std::max(err, std::abs(norms[i] - ref_norms[i]));
    check_close("FunctionVector feed with keep (round " + std::to_string(round) + "): norms", err, 1.0);
    check(v.num_local_nodes() == nodes_before, "FunctionVector feed with keep: nodes restored",
          double(v.num_local_nodes()) - double(nodes_before), 0);
  }

  /* feed without keep and store into the same vector: v <- transform(v, U) */
  madness::Tensor<double> U(static_cast<long>(N), static_cast<long>(N));
  for (long i = 0; i < long(N); ++i)
    for (long j = 0; j < long(N); ++j) U(i, j) = (i == j) ? 1.0 : 0.1*(i + 1);
  {
    Graph G(K);
    CompressedEdge in_e, out_e;
    G.add(v.make_feed(G.control, in_e, false));
    G.add(mra::make_transform<T, NDIM>(fns, fns, K, device_matrix(U), in_e, out_e));
    G.add(v.make_store(out_e, N));
    G.execute();
  }
  vec_t ref = madness::transform(world, f, U, 0.0, true);
  madness::compress(world, ref);

  /* overlap through a kept vector (one edge into both inputs plus the restore) */
  {
    Graph G(K);
    CompressedEdge e;
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 2>> result_e;
    G.add(v.make_feed(G.control, e, true));
    G.add(mra::make_matrix_inner<T, NDIM>(fns, fns, K, e, e, result_e));
    madness::Tensor<double> S(static_cast<long>(N), static_cast<long>(N));
    G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 2>& r) {
      const T* data = r.current_view().data();
      for (mra::size_type i = 0; i < N; ++i)
        for (mra::size_type j = 0; j < N; ++j) S(i, j) = data[i*N + j];
    }, ttg::edges(result_e), ttg::edges(), "sink"));
    G.execute();
    world.gop.sum(S.ptr(), S.size());
    auto Sref = madness::matrix_inner(world, ref, ref);
    check_close("FunctionVector in-place transform: overlap", (S - Sref).absmax(), Sref.absmax());
  }

  /* back to MADNESS */
  {
    Graph G(K);
    CompressedEdge e;
    vec_t result = empty_like(f.front(), N);
    G.add(v.make_feed(G.control, e, true));
    G.add(mra::vmra::make_vmra_store(result, e, true /* add_leaves */));
    G.execute();
    check_close("FunctionVector in-place transform: functions", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "FunctionVector download");
  }
}

static void test_multiply_broadcast(madness::World& world, mra::size_type K, real_function_t& a, vec_t& b) {
  const mra::size_type N = b.size();
  auto D = std::make_unique<mra::Domain<NDIM>[]>(1);
  D[0].set_cube(-Length, Length);
  auto db = ttg::Buffer<mra::Domain<NDIM>>(std::move(D), 1);

  vec_t av = {a};
  madness::reconstruct(world, av);
  madness::reconstruct(world, b);
  Graph G(K);
  ReconstructedEdge a_e, b_e, out_e;
  G.add(mra::vmra::make_vmra_load(av, G.control, a_e, "load_a"));
  G.add(mra::vmra::make_vmra_load(b, G.control, b_e, "load_b"));
  G.add(mra::make_multiply_broadcast<T, NDIM>(db, make_functions(1), make_functions(N), G.functiondata, K, a_e, b_e, out_e));
  vec_t result = empty_like(b.front(), N);
  G.add(mra::vmra::make_vmra_store(result, out_e));
  G.execute();

  vec_t ref = madness::mul(world, a, b);
  check_close("multiply_broadcast", max_diff_norm(world, ref, result), max_norm(world, ref));
  check_well_formed(world, result, "multiply_broadcast");
}

static auto make_domain() {
  auto D = std::make_unique<mra::Domain<NDIM>[]>(1);
  D[0].set_cube(-Length, Length);
  return ttg::Buffer<mra::Domain<NDIM>>(std::move(D), 1);
}

static void test_square(madness::World& world, mra::size_type K, vec_t& f) {
  const mra::size_type N = f.size();
  auto db = make_domain();
  madness::reconstruct(world, f);

  /* f_i^2 */
  {
    Graph G(K);
    ReconstructedEdge f_e, sq_e;
    madness::reconstruct(world, f);
    G.add(mra::vmra::make_vmra_load(f, G.control, f_e, "load"));
    G.add(mra::make_square<T, NDIM>(db, make_functions(N), G.functiondata, K, f_e, sq_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, sq_e));
    G.execute();
    vec_t ref = madness::square(world, f);
    check_close("square", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "square");
  }

  /* sum_i occ_i f_i^2, as SCF::make_density */
  {
    madness::Tensor<double> occ(static_cast<long>(N), 1L);
    for (long i = 0; i < long(N); ++i) occ(i, 0) = 2.0 - 0.5*i;
    Graph G(K);
    ReconstructedEdge f_e, sq_e;
    CompressedEdge c_e, rho_e;
    madness::reconstruct(world, f);
    G.add(mra::vmra::make_vmra_load(f, G.control, f_e, "load"));
    G.add(mra::make_square<T, NDIM>(db, make_functions(N), G.functiondata, K, f_e, sq_e));
    G.add(mra::make_compress(make_functions(N), K, false, G.functiondata, sq_e, c_e, "compress"));
    G.add(mra::make_transform<T, NDIM>(make_functions(N), make_functions(1), K, device_matrix(occ), c_e, rho_e));
    vec_t rho = empty_like(f.front(), 1);
    G.add(mra::vmra::make_vmra_store(rho, rho_e, true /* add_leaves */));
    G.execute();
    vec_t vsq = madness::square(world, f);
    madness::compress(world, vsq);
    vec_t ref = {madness::copy(vsq[0]).scale(occ(0, 0))};
    for (long i = 1; i < long(N); ++i) ref[0].gaxpy(1.0, vsq[i], occ(i, 0));
    check_close("density", max_diff_norm(world, ref, rho), max_norm(world, ref));
    check_well_formed(world, rho, "density");
  }
}

/**
 * Products of compressed inputs without reconstructing them (make_square_compressed,
 * make_multiply_compressed), against MADNESS: reconstructed output, and compressed
 * output through make_compress.
 */
static void test_multiply_compressed(madness::World& world, mra::size_type K, real_function_t& a, vec_t& f, vec_t& h) {
  const mra::size_type N = f.size();
  auto db = make_domain();

  /* f_i^2 */
  {
    Graph G(K);
    CompressedEdge f_e;
    ReconstructedEdge sq_e;
    G.load_compressed(f, f_e, "f");
    G.add(mra::make_square_compressed<T, NDIM>(db, make_functions(N), G.functiondata, K, f_e, sq_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, sq_e));
    G.execute();
    vec_t ref = madness::square(world, f);
    check_close("square_compressed", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "square_compressed");
  }

  /* f_i^2, compressed */
  {
    Graph G(K);
    CompressedEdge f_e, c_e;
    ReconstructedEdge sq_e;
    G.load_compressed(f, f_e, "f");
    G.add(mra::make_square_compressed<T, NDIM>(db, make_functions(N), G.functiondata, K, f_e, sq_e));
    G.add(mra::make_compress(make_functions(N), K, false, G.functiondata, sq_e, c_e, "compress"));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, c_e, true /* add_leaves */));
    G.execute();
    vec_t ref = madness::square(world, f);
    check_close("square_compressed, compressed output", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "square_compressed, compressed output");
  }

  /* the products with one and with two tree levels per task */
  for (int levels : {1, 2}) {
    mra::set_multiply_compressed_levels(levels);
    const std::string lv = " (" + std::to_string(levels) + " levels)";
    /* f_i * h_i: trees differ per function */
    {
      Graph G(K);
      CompressedEdge f_e, h_e;
      ReconstructedEdge prod_e;
      G.load_compressed(f, f_e, "f");
      G.load_compressed(h, h_e, "h");
      G.add(mra::make_multiply_compressed<T, NDIM>(db, make_functions(N), make_functions(N), G.functiondata, K,
                                                   f_e, h_e, prod_e));
      vec_t result = empty_like(f.front(), N);
      G.add(mra::vmra::make_vmra_store(result, prod_e));
      G.execute();
      madness::reconstruct(world, f);
      madness::reconstruct(world, h);
      vec_t ref = madness::mul(world, f, h);
      check_close("multiply_compressed" + lv, max_diff_norm(world, ref, result), max_norm(world, ref));
      check_well_formed(world, result, "multiply_compressed" + lv);
    }

    /* a * f_i: a is deeper than f in places and shallower in others */
    {
      vec_t av = {a};
      Graph G(K);
      CompressedEdge a_e, f_e, c_e;
      ReconstructedEdge prod_e;
      G.load_compressed(av, a_e, "a");
      G.load_compressed(f, f_e, "f");
      G.add(mra::make_multiply_compressed<T, NDIM>(db, make_functions(1), make_functions(N), G.functiondata, K,
                                                   a_e, f_e, prod_e));
      G.add(mra::make_compress(make_functions(N), K, false, G.functiondata, prod_e, c_e, "compress"));
      vec_t result = empty_like(f.front(), N);
      G.add(mra::vmra::make_vmra_store(result, c_e, true /* add_leaves */));
      G.execute();
      madness::reconstruct(world, av);
      madness::reconstruct(world, f);
      vec_t ref = madness::mul(world, a, f);
      check_close("multiply_compressed broadcast, compressed output" + lv, max_diff_norm(world, ref, result), max_norm(world, ref));
      check_well_formed(world, result, "multiply_compressed broadcast, compressed output" + lv);
    }
  }
  mra::set_multiply_compressed_levels(1);

  /* two levels, compressed from the packed output without unpacking it */
  using PackedEdge = ttg::Edge<mra::Key<NDIM>, mra::CombinedReconstructedNode<T, NDIM>>;
  {
    Graph G(K);
    CompressedEdge f_e, h_e, c_e;
    ReconstructedEdge prod_e;
    PackedEdge packed_e;
    G.load_compressed(f, f_e, "f");
    G.load_compressed(h, h_e, "h");
    G.add(mra::make_multiply_compressed_combined<T, NDIM>(db, make_functions(N), make_functions(N), G.functiondata,
                                                          K, f_e, h_e, prod_e, packed_e));
    G.add(mra::make_compress_combined(make_functions(N), K, false, G.functiondata, prod_e, packed_e, c_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, c_e, true /* add_leaves */));
    G.execute();
    madness::reconstruct(world, f);
    madness::reconstruct(world, h);
    vec_t ref = madness::mul(world, f, h);
    check_close("multiply_compressed_combined + compress_combined", max_diff_norm(world, ref, result),
                max_norm(world, ref));
    check_well_formed(world, result, "multiply_compressed_combined + compress_combined");
  }
  {
    vec_t av = {a};
    Graph G(K);
    CompressedEdge a_e, f_e, c_e;
    ReconstructedEdge prod_e;
    PackedEdge packed_e;
    G.load_compressed(av, a_e, "a");
    G.load_compressed(f, f_e, "f");
    G.add(mra::make_multiply_compressed_combined<T, NDIM>(db, make_functions(1), make_functions(N), G.functiondata,
                                                          K, a_e, f_e, prod_e, packed_e));
    G.add(mra::make_compress_combined(make_functions(N), K, false, G.functiondata, prod_e, packed_e, c_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, c_e, true /* add_leaves */));
    G.execute();
    madness::reconstruct(world, av);
    madness::reconstruct(world, f);
    vec_t ref = madness::mul(world, a, f);
    check_close("multiply_compressed_combined broadcast + compress_combined", max_diff_norm(world, ref, result),
                max_norm(world, ref));
    check_well_formed(world, result, "multiply_compressed_combined broadcast + compress_combined");
  }
}

/**
 * The three derivatives of compressed inputs in one descent (make_gradient_compressed),
 * against madness::Derivative, and the kinetic-energy matrix built from them.
 */
static void test_gradient_compressed(madness::World& world, mra::size_type K, vec_t& f, const std::string& label) {
  const mra::size_type N = f.size();
  auto db = make_domain();
  auto fns = make_functions(N);
  auto grad = madness::gradient_operator<double, 3>(world);

  /* each axis */
  {
    Graph G(K);
    CompressedEdge f_e;
    std::array<ReconstructedEdge, NDIM> d_e;
    G.load_compressed(f, f_e, "f");
    G.add(mra::make_gradient_compressed<T, NDIM>(db, fns, G.functiondata, K, f_e, d_e));
    std::array<vec_t, NDIM> result;
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      result[axis] = empty_like(f.front(), N);
      G.add(mra::vmra::make_vmra_store(result[axis], d_e[axis]));
    }
    G.execute();
    madness::reconstruct(world, f);
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      const std::string what = "gradient_compressed " + label + " axis " + std::to_string(axis);
      vec_t ref = madness::apply(world, *grad[axis], f);
      check_close(what, max_diff_norm(world, ref, result[axis]), max_norm(world, ref));
      check_well_formed(world, result[axis], what);
    }
  }

  /* kinetic-energy matrix 1/2 sum_axis <d f_i|d f_j> */
  {
    Graph G(K);
    CompressedEdge f_e;
    std::array<ReconstructedEdge, NDIM> d_e;
    std::array<CompressedEdge, NDIM> c_e;
    std::array<ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 2>>, NDIM> m_e;
    madness::Tensor<double> kin(static_cast<long>(N), static_cast<long>(N));
    std::mutex m;
    G.load_compressed(f, f_e, "f");
    G.add(mra::make_gradient_compressed<T, NDIM>(db, fns, G.functiondata, K, f_e, d_e));
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      G.add(mra::make_compress(fns, K, false, G.functiondata, d_e[axis], c_e[axis], "compress"));
      G.add(mra::make_matrix_inner<T, NDIM>(fns, fns, K, c_e[axis], c_e[axis], m_e[axis]));
      G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 2>& r) {
        const T* data = r.current_view().data();
        std::lock_guard<std::mutex> lock(m);
        for (mra::size_type i = 0; i < N; ++i)
          for (mra::size_type j = 0; j < N; ++j) kin(i, j) += 0.5*data[i*N + j];
      }, ttg::edges(m_e[axis]), ttg::edges(), "sink"));
    }
    G.execute();
    world.gop.sum(kin.ptr(), kin.size());
    madness::reconstruct(world, f);
    madness::Tensor<double> ref(static_cast<long>(N), static_cast<long>(N));
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      vec_t d = madness::apply(world, *grad[axis], f);
      ref += 0.5*madness::matrix_inner(world, d, d);
    }
    check_close("gradient_compressed " + label + " kinetic-energy matrix", (kin - ref).absmax(), ref.absmax());
  }
}

static void test_derivative(madness::World& world, mra::size_type K, vec_t& f) {
  const mra::size_type N = f.size();
  auto db = make_domain();
  auto fns = make_functions(N);
  madness::reconstruct(world, f);
  auto grad = madness::gradient_operator<double, 3>(world);

  /* each axis, against madness::Derivative */
  for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
    const std::string what = "derivative axis " + std::to_string(axis);
    Graph G(K);
    ReconstructedEdge f_e, d_e;
    madness::reconstruct(world, f);
    G.add(mra::vmra::make_vmra_load(f, G.control, f_e, "load"));
    G.add(mra::make_derivative<T, NDIM>(db, fns, G.functiondata, K, axis, f_e, d_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, d_e));
    G.execute();
    vec_t ref = madness::apply(world, *grad[axis], f);
    check_close(what, max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, what);
  }

  /* kinetic-energy matrix 1/2 sum_axis <d f_i|d f_j>, the three derivatives reading one input edge;
   * the three compress and the three matrix_inner instances each share a batch group */
  {
    mra::BatchGroup compress_group, inner_group;
    Graph G(K);
    ReconstructedEdge f_e;
    std::array<ReconstructedEdge, NDIM> d_e;
    std::array<CompressedEdge, NDIM> c_e;
    std::array<ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 2>>, NDIM> m_e;
    madness::Tensor<double> kin(static_cast<long>(N), static_cast<long>(N));
    std::mutex m;
    madness::reconstruct(world, f);
    G.add(mra::vmra::make_vmra_load(f, G.control, f_e, "load"));
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      G.add(mra::make_derivative<T, NDIM>(db, fns, G.functiondata, K, axis, f_e, d_e[axis]));
      G.add(mra::make_compress(fns, K, false, G.functiondata, d_e[axis], c_e[axis], "compress",
                               ttg::Void{}, ttg::Void{}, false, T{}, 0, T{}, compress_group));
      G.add(mra::make_matrix_inner<T, NDIM>(fns, fns, K, c_e[axis], c_e[axis], m_e[axis], "matrix_inner",
                                            ttg::Void{}, ttg::Void{}, inner_group));
      G.add(ttg::make_tt([&](const mra::Key<NDIM>&, const mra::DenseTensor<T, 2>& r) {
        const T* data = r.current_view().data();
        std::lock_guard<std::mutex> lock(m);
        for (mra::size_type i = 0; i < N; ++i)
          for (mra::size_type j = 0; j < N; ++j) kin(i, j) += 0.5*data[i*N + j];
      }, ttg::edges(m_e[axis]), ttg::edges(), "sink"));
    }
    G.execute();
    world.gop.sum(kin.ptr(), kin.size());
    madness::Tensor<double> ref(static_cast<long>(N), static_cast<long>(N));
    for (mra::Dimension axis = 0; axis < NDIM; ++axis) {
      vec_t d = madness::apply(world, *grad[axis], f);
      ref += 0.5*madness::matrix_inner(world, d, d);
    }
    check_close("kinetic-energy matrix", (kin - ref).absmax(), ref.absmax());

    /* make_inner cannot join a group of make_matrix_inner instances */
    bool threw = false;
    try {
      CompressedEdge a, b;
      ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> r;
      mra::make_inner<T, NDIM>(fns, K, a, b, r, "inner_bad", ttg::Void{}, ttg::Void{}, inner_group);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw || !mra::batching_enabled(), "batch group rejects inner in a matrix_inner group", threw ? 0 : 1, 0);
  }
}

static void test_transform_edge(madness::World& world, mra::size_type K, vec_t& f) {
  const mra::size_type N = f.size();
  auto fns = make_functions(N);
  using matrix_t = mra::DenseTensor<T, 2>;
  /* U(i,j) = S(i,j) / S(i,i) from the overlap S, computed at the root while the graph runs */
  auto make_U = [](const madness::Tensor<double>& S) {
    madness::Tensor<double> U(S.dim(0), S.dim(1));
    for (long i = 0; i < S.dim(0); ++i)
      for (long j = 0; j < S.dim(1); ++j) U(i, j) = S(i, j) / S(i, i);
    return U;
  };
  Graph G(K);
  CompressedEdge fe, out_e;
  ttg::Edge<mra::Key<NDIM>, matrix_t> S_e, U_e;
  G.load_compressed(f, fe, "f");
  G.add(mra::make_matrix_inner<T, NDIM>(fns, fns, K, fe, fe, S_e));
  G.add(ttg::make_tt([N, make_U](const mra::Key<NDIM>& key, const matrix_t& S) {
    madness::Tensor<double> Sh(static_cast<long>(N), static_cast<long>(N));
    for (mra::size_type i = 0; i < N; ++i)
      for (mra::size_type j = 0; j < N; ++j) Sh(i, j) = S.current_view().data()[i*N + j];
    madness::Tensor<double> Uh = make_U(Sh);
    matrix_t U(std::array<mra::size_type, 2>{N, N});
    for (mra::size_type i = 0; i < N; ++i)
      for (mra::size_type j = 0; j < N; ++j) U.buffer().host_ptr()[i*N + j] = Uh(i, j);
    ttg::send<0>(key, std::move(U));
  }, ttg::edges(S_e), ttg::edges(U_e), "make_U"));
  G.add(mra::make_transform<T, NDIM>(fns, fns, K, U_e, fe, out_e));
  vec_t result = empty_like(f.front(), N);
  G.add(mra::vmra::make_vmra_store(result, out_e, true /* add_leaves */));
  G.execute();
  vec_t ref = madness::transform(world, f, make_U(madness::matrix_inner(world, f, f)), 0.0, true);
  madness::compress(world, ref);
  check_close("transform with U from an edge", max_diff_norm(world, ref, result), max_norm(world, ref));
  check_well_formed(world, result, "transform with U from an edge");
}

static void test_concat(madness::World& world, mra::size_type K, vec_t& f, vec_t& g) {
  const mra::size_type NA = f.size(), NB = g.size(), N = NA + NB;
  vec_t fg = f;
  fg.insert(fg.end(), g.begin(), g.end());

  /* [f, g] */
  {
    Graph G(K);
    CompressedEdge fe, ge, out_e;
    G.load_compressed(f, fe, "f");
    G.load_compressed(g, ge, "g");
    G.add(mra::make_concat<T, NDIM>(make_functions(NA), make_functions(NB), K, fe, ge, out_e));
    vec_t result = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result, out_e, true /* add_leaves */));
    G.execute();
    vec_t ref = madness::copy(world, fg);
    madness::compress(world, ref);
    check_close("concat", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "concat");
  }

  /* [f, g] and [g, f] at once, the two compress and the two concat instances each
   * sharing a batch group so that their tasks are batched together */
  {
    mra::BatchGroup compress_group, concat_group;
    Graph G(K);
    CompressedEdge fe, ge, fg_e, gf_e;
    G.load_compressed(f, fe, "f", compress_group);
    G.load_compressed(g, ge, "g", compress_group);
    G.add(mra::make_concat<T, NDIM>(make_functions(NA), make_functions(NB), K, fe, ge, fg_e, "concat_fg",
                                    ttg::Void{}, ttg::Void{}, concat_group));
    G.add(mra::make_concat<T, NDIM>(make_functions(NB), make_functions(NA), K, ge, fe, gf_e, "concat_gf",
                                    ttg::Void{}, ttg::Void{}, concat_group));
    vec_t result_fg = empty_like(f.front(), N), result_gf = empty_like(f.front(), N);
    G.add(mra::vmra::make_vmra_store(result_fg, fg_e, true /* add_leaves */));
    G.add(mra::vmra::make_vmra_store(result_gf, gf_e, true /* add_leaves */));
    G.execute();
    vec_t gf = g;
    gf.insert(gf.end(), f.begin(), f.end());
    vec_t ref_fg = madness::copy(world, fg), ref_gf = madness::copy(world, gf);
    madness::compress(world, ref_fg);
    madness::compress(world, ref_gf);
    check_close("grouped concat [f,g]", max_diff_norm(world, ref_fg, result_fg), max_norm(world, ref_fg));
    check_close("grouped concat [g,f]", max_diff_norm(world, ref_gf, result_gf), max_norm(world, ref_gf));
    check_well_formed(world, result_fg, "grouped concat [f,g]");
    check_well_formed(world, result_gf, "grouped concat [g,f]");

    /* instances that disagree on the shared batch parameters cannot join a group */
    bool threw = false;
    try {
      CompressedEdge a, b, c;
      mra::make_concat<T, NDIM>(make_functions(NA), make_functions(NB), K + 1, a, b, c, "concat_bad",
                                ttg::Void{}, ttg::Void{}, concat_group);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw || !mra::batching_enabled(), "batch group rejects a different K", threw ? 0 : 1, 0);
  }

  /* a combination of functions of both sets: transform of the concatenated set */
  {
    madness::Tensor<double> U(static_cast<long>(N), static_cast<long>(NA));
    for (long i = 0; i < long(NA); ++i) {
      U(i, i) = 0.5;
      U(NA + (i % NB), i) = -1.0 - i;
    }
    Graph G(K);
    CompressedEdge fe, ge, cat_e, out_e;
    G.load_compressed(f, fe, "f");
    G.load_compressed(g, ge, "g");
    G.add(mra::make_concat<T, NDIM>(make_functions(NA), make_functions(NB), K, fe, ge, cat_e));
    G.add(mra::make_transform<T, NDIM>(make_functions(N), make_functions(NA), K, device_matrix(U), cat_e, out_e));
    vec_t result = empty_like(f.front(), NA);
    G.add(mra::vmra::make_vmra_store(result, out_e, true /* add_leaves */));
    G.execute();
    vec_t ref = madness::transform(world, fg, U, 0.0, true);
    madness::compress(world, ref);
    check_close("transform of concat", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, "transform of concat");
  }
}

/**
 * Batches of functions placed on process groups (FunctionGroupLayout, FunctionGroupProcs): the layout's
 * arithmetic, and functions projected in batches of different sizes, held by a FunctionVector
 * on their batches' groups and fed by a graph that starts with a single batch. The Gaussians
 * are normalized, so every norm is 1 up to the projection's precision.
 */
static void test_batched_function_vector(madness::World& world, mra::size_type K) {
  const int nproc = world.size(), rank = world.rank();

  /* the layout: offsets, local indices, and groups that partition the processes */
  {
    bool ok = true;
    const auto layout = mra::FunctionGroupLayout::even(10, 4, 3, 0);   // sizes 3 3 2 2 on 3 processes
    ok = ok && layout.num_functions() == 10 && layout.num_groups() == 4;
    ok = ok && layout.group_size(0) == 3 && layout.group_size(3) == 2 && layout.offset(2) == 6;
    for (mra::size_type g = 0; g < 10; ++g) {
      const auto [b, l] = layout.locate(g);
      ok = ok && layout.global_index(b, l) == g && layout.group_index(g) == mra::size_type(b);
    }
    for (int nb = 1; nb <= 7; ++nb) {   // every process in a group, groups contiguous
      const mra::FunctionGroupProcs groups(nb, 4);
      std::vector<int> count(4, 0);
      int prev_last = 0;
      for (mra::FunctionGroup b = 0; b < nb; ++b) {
        const auto [first, last] = groups.group_pes(b);
        ok = ok && first < last && last <= 4 && (nb > 4 ? first >= prev_last - 1 : first == prev_last);
        for (int p = first; p < last; ++p) ++count[p];
        prev_last = last;
      }
      for (int p = 0; p < 4; ++p) ok = ok && (nb <= 4 ? count[p] == 1 : count[p] >= 1);
    }
    check(ok, "FunctionGroupLayout and FunctionGroupProcs arithmetic", ok ? 0 : 1, 0);
  }

  auto domain = make_domain();
  const mra::Domain<NDIM> D = *domain.host_ptr();
  mra::FunctionData<T, NDIM> functiondata(K, mra::FunctionData<T, NDIM>::BC_FREE);
  const T precision = 1e-6;
  const int max_level = 0;   // adaptive: make_project takes a positive level as a forced, uniform one

  /* nodes go to their batch's group, spread over it by their position */
  auto group_keymap = [](const std::shared_ptr<mra::FunctionGroupLayout>& layout) {
    return [layout](const mra::Key<NDIM>& key) {
      const auto [first, last] = layout->group_pes(key.group());
      const auto anc = key.level() <= 2 ? key : key.parent(key.level() - 2);
      return first + int(anc.hash() % (last - first));
    };
  };

  /* N normalized Gaussians of different widths and centers in nb batches: 3 2 2 (several batches
   * per process), 3 2 (groups of processes on 3 or more), all in one */
  for (const auto [N, nb] : {std::pair<mra::size_type, mra::FunctionGroup>{7, 3}, {5, 2}, {7, 1}}) {
    const std::string what = "batched FunctionVector, " + std::to_string(N) + " functions in "
                             + std::to_string(nb) + " batches: ";
    auto layout = std::make_shared<mra::FunctionGroupLayout>(mra::FunctionGroupLayout::even(N, nb, nproc, rank));
    auto fns = mra::make_functionset<mra::Gaussian<T, NDIM>>(layout);
    auto view = fns->current_view();
    for (mra::size_type i = 0; i < N; ++i) {
      mra::Coordinate<T, NDIM> r;
      for (std::size_t d = 0; d < NDIM; ++d) r[d] = 0.3*double(i) - 0.5*double(d);
      view[i] = mra::Gaussian<T, NDIM>(D, 20.0/(i+1), r, 2);
    }

    /* project and compress, a root per batch, and store */
    mra::FunctionVector<T, NDIM> v;
    {
      std::vector<std::unique_ptr<ttg::TTBase>> tts;
      ttg::Edge<mra::Key<NDIM>, void> control;
      ReconstructedEdge projected;
      CompressedEdge compressed;
      tts.push_back(mra::make_project(domain, fns, K, max_level, functiondata, precision, 0, T(1.0), control,
                                      projected, "project", group_keymap(layout)));
      tts.push_back(mra::make_compress(fns, K, false, functiondata, projected, compressed, "compress",
                                       group_keymap(layout)));
      tts.push_back(v.make_store(compressed, N, "store", group_keymap(layout)));
      auto start = mra::make_start(fns, control);
      [[maybe_unused]] bool connected = make_graph_executable(start.get());
      if (rank == 0) start->invoke();
      ttg::execute();
      ttg::fence();
    }
    long misplaced = 0, batches_held = 0;
    std::vector<bool> held(nb, false);
    v.for_each_local_node([&](const auto& key, const auto&) {
      misplaced += !layout->procs().is_member(key.group(), rank);
      held[key.group()] = true;
    });
    for (bool h : held) batches_held += h;
    world.gop.sum(misplaced);
    world.gop.sum(batches_held);
    check(misplaced == 0, what + "nodes on their batch's group", misplaced, 0);
    if (nproc == 1) check(batches_held == long(nb), what + "all batches held", batches_held, nb);

    /* feed in a graph started with a single batch: the feed sends all batches */
    std::vector<double> norms(N, 0.0);
    {
      std::vector<std::unique_ptr<ttg::TTBase>> tts;
      std::mutex m;
      ttg::Edge<mra::Key<NDIM>, void> control;
      CompressedEdge fed;
      ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> norm_e;
      tts.push_back(v.make_feed(control, fed, true, "feed", group_keymap(layout)));
      tts.push_back(mra::make_norm(fns, K, fed, norm_e, "norm", group_keymap(layout)));
      tts.push_back(ttg::make_tt([&](const mra::Key<NDIM>& key, const mra::DenseTensor<T, 1>& n) {
        std::lock_guard<std::mutex> lock(m);
        for (mra::size_type l = 0; l < layout->group_size(key.group()); ++l)
          norms[layout->global_index(key.group(), l)] = n.current_view().data()[l];
      }, ttg::edges(norm_e), ttg::edges(), "norm_sink"));
      auto start_fns = make_functions(1);
      auto start = mra::make_start(start_fns, control);
      [[maybe_unused]] bool connected = make_graph_executable(start.get());
      if (rank == 0) start->invoke();
      ttg::execute();
      ttg::fence();
    }
    world.gop.sum(norms.data(), norms.size());
    double err = 0.0;
    for (mra::size_type i = 0; i < N; ++i) err = std::max(err, std::abs(norms[i] - 1.0));
    check(err < 1e-5, what + "norms of the normalized Gaussians", err, 1e-5);
  }
}

/**
 * MADNESS functions loaded in batches (make_vmra_load with a layout), held by a FunctionVector
 * on their batches' groups, reduced per batch (norms, <f_i|f_i>) and stored back in batches
 * (make_vmra_store with the layout), against MADNESS.
 */
static void test_batched_vmra(madness::World& world, mra::size_type K, vec_t& v, const std::vector<mra::size_type>& sizes) {
  const int nproc = world.size(), rank = world.rank();
  const mra::size_type N = v.size();
  std::string what = "batched vmra, batches";
  for (auto s : sizes) what += " " + std::to_string(s);
  what += ": ";
  auto layout = std::make_shared<const mra::FunctionGroupLayout>(
                  sizes, mra::FunctionGroupProcs(mra::FunctionGroup(sizes.size()), nproc), rank);
  auto fns = mra::make_functionset<mra::Gaussian<T, NDIM>>(std::const_pointer_cast<mra::FunctionGroupLayout>(layout));
  auto keymap = [layout](const mra::Key<NDIM>& key) {
    const auto [first, last] = layout->group_pes(key.group());
    const auto anc = key.level() <= 2 ? key : key.parent(key.level() - 2);
    return first + int(anc.hash() % (last - first));
  };
  mra::FunctionData<T, NDIM> functiondata(K, mra::FunctionData<T, NDIM>::BC_FREE);

  /* load (reconstructed, compressed in the graph) and store */
  mra::FunctionVector<T, NDIM> fv;
  {
    madness::reconstruct(world, v);
    Graph G(K);
    ReconstructedEdge reconstructed;
    CompressedEdge compressed;
    G.add(mra::vmra::make_vmra_load(v, G.control, reconstructed, "load", layout));
    G.add(mra::make_compress(fns, K, false, functiondata, reconstructed, compressed, "compress", keymap));
    G.add(fv.make_store(compressed, N, "store", keymap, ttg::Void{}, layout));
    G.execute();
  }
  long misplaced = 0;
  fv.for_each_local_node([&](const auto& key, const auto&) { misplaced += !layout->procs().is_member(key.group(), rank); });
  world.gop.sum(misplaced);
  check(misplaced == 0, what + "nodes on their batch's group", misplaced, 0);
  check(fv.layout() == layout, what + "the vector keeps its layout", fv.layout() == layout ? 0 : 1, 0);

  /* norms and <f_i|f_i> by batch, and the functions stored back */
  std::vector<double> norms(N, 0.0), self(N, 0.0);
  vec_t out = empty_like(v.front(), N);
  {
    Graph G(K);
    std::mutex m;
    CompressedEdge fed;
    ttg::Edge<mra::Key<NDIM>, mra::DenseTensor<T, 1>> norm_e, inner_e;
    G.add(fv.make_feed(G.control, fed, true, "feed", keymap));
    G.add(mra::make_norm(fns, K, fed, norm_e, "norm", keymap));
    G.add(mra::make_inner<T, NDIM>(fns, K, fed, fed, inner_e, "inner", keymap));
    auto sink = [&](std::vector<double>& to) {
      return [&](const mra::Key<NDIM>& key, const mra::DenseTensor<T, 1>& r) {
        std::lock_guard<std::mutex> lock(m);
        for (mra::size_type l = 0; l < layout->group_size(key.group()); ++l)
          to[layout->global_index(key.group(), l)] = r.current_view().data()[l];
      };
    };
    G.add(ttg::make_tt(sink(norms), ttg::edges(norm_e), ttg::edges(), "norm_sink"));
    G.add(ttg::make_tt(sink(self), ttg::edges(inner_e), ttg::edges(), "inner_sink"));
    G.add(mra::vmra::make_vmra_store(out, fed, true /* add_leaves */, madness::TreeState::compressed, "store", layout));
    G.execute();
  }
  world.gop.sum(norms.data(), norms.size());
  world.gop.sum(self.data(), self.size());
  const std::vector<double> ref_norms = madness::norm2s(world, v);
  const auto ref_self = madness::inner(world, v, v);
  double dn = 0.0, ds = 0.0, max = 0.0;
  for (mra::size_type i = 0; i < N; ++i) {
    dn = std::max(dn, std::abs(norms[i] - ref_norms[i]));
    ds = std::max(ds, std::abs(self[i] - ref_self(i)));
    max = std::max(max, ref_norms[i]);
  }
  check_close(what + "norms by batch", dn, max);
  check_close(what + "<f_i|f_i> by batch", ds, max*max);
  check_close(what + "stored back", max_diff_norm(world, out, v), max_norm(world, v));
  check_well_formed(world, out, what + "stored back");
}

/**
 * Operations on functions in batches, against MADNESS: a single function applied to all of
 * them (loaded in batch 0, replicated into every batch, make_replicate), and a transform that
 * is block-diagonal in the batches (each batch transforms its own functions).
 */
static void test_batched_ops(madness::World& world, mra::size_type K, real_function_t& a, vec_t& v,
                             const std::vector<mra::size_type>& sizes) {
  const int nproc = world.size(), rank = world.rank();
  const mra::size_type N = v.size();
  const mra::FunctionGroup nb = mra::FunctionGroup(sizes.size());
  std::string what = "batched ops, batches";
  for (auto s : sizes) what += " " + std::to_string(s);
  what += ": ";
  const mra::FunctionGroupProcs groups(nb, nproc);
  auto layout = std::make_shared<const mra::FunctionGroupLayout>(sizes, groups, rank);
  auto fns = mra::make_functionset<mra::Gaussian<T, NDIM>>(std::const_pointer_cast<mra::FunctionGroupLayout>(layout));
  /* the single function: one batch, and replicated, one in each batch */
  auto one = std::make_shared<mra::FunctionGroupLayout>(mra::FunctionGroupLayout::even(1, 1, nproc, rank));
  auto fns_one = mra::make_functionset<mra::Gaussian<T, NDIM>>(one);
  auto fns_rep = mra::make_functionset<mra::Gaussian<T, NDIM>>(
                   std::make_shared<mra::FunctionGroupLayout>(std::vector<mra::size_type>(nb, 1), groups, rank));
  auto keymap = [groups](const mra::Key<NDIM>& key) {
    const auto [first, last] = groups.group_pes(key.group());
    const auto anc = key.level() <= 2 ? key : key.parent(key.level() - 2);
    return first + int(anc.hash() % (last - first));
  };
  auto db = make_domain();
  vec_t av = {a};
  madness::reconstruct(world, av);
  madness::reconstruct(world, v);

  /* the functions in batches, and a in batch 0 */
  auto load = [&](Graph& G, CompressedEdge& v_e, CompressedEdge& a_e) {
    madness::reconstruct(world, av);   // the references leave them compressed
    madness::reconstruct(world, v);
    ReconstructedEdge v_r, a_r;
    G.add(mra::vmra::make_vmra_load(v, G.control, v_r, "load_v", layout));
    G.add(mra::make_compress(fns, K, false, G.functiondata, v_r, v_e, "compress_v", keymap));
    G.add(mra::vmra::make_vmra_load(av, G.control, a_r, "load_a"));
    G.add(mra::make_compress(fns_one, K, false, G.functiondata, a_r, a_e, "compress_a", keymap));
  };

  /* a * v_i, a replicated into every batch */
  {
    Graph G(K);
    CompressedEdge v_e, a_e, a_rep, c_e;
    ReconstructedEdge prod_e;
    load(G, v_e, a_e);
    G.add(mra::make_replicate<T, NDIM>(a_e, a_rep, nb, "replicate", keymap));
    G.add(mra::make_multiply_compressed<T, NDIM>(db, fns_rep, fns, G.functiondata, K, a_rep, v_e, prod_e,
                                                 "multiply", keymap));
    G.add(mra::make_compress(fns, K, false, G.functiondata, prod_e, c_e, "compress", keymap));
    vec_t result = empty_like(v.front(), N);
    G.add(mra::vmra::make_vmra_store(result, c_e, true /* add_leaves */, madness::TreeState::compressed, "store", layout));
    G.execute();
    vec_t ref = madness::mul(world, a, v);
    check_close(what + "a * v_i, a replicated", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, what + "a * v_i, a replicated");
  }

  /* sum_i v_i U(i,j) with U block-diagonal in the batches */
  {
    madness::Tensor<double> U(N, N);
    for (mra::FunctionGroup b = 0; b < nb; ++b) {
      const auto o = layout->offset(b), n = layout->group_size(b);
      for (mra::size_type i = 0; i < n; ++i)
        for (mra::size_type j = 0; j < n; ++j) U(o + i, o + j) = 0.3 + 0.1*double(i) - 0.25*double(j) + (i == j ? 1.0 : 0.0);
    }
    Graph G(K);
    CompressedEdge v_e, a_e, t_e;
    load(G, v_e, a_e);
    G.add(mra::make_transform<T, NDIM>(fns, fns, K, device_matrix(U), v_e, t_e, "transform", keymap));
    vec_t result = empty_like(v.front(), N);
    G.add(mra::vmra::make_vmra_store(result, t_e, true /* add_leaves */, madness::TreeState::compressed, "store", layout));
    G.execute();
    vec_t ref = madness::transform(world, v, U);
    check_close(what + "transform block-diagonal in the batches", max_diff_norm(world, ref, result), max_norm(world, ref));
    check_well_formed(world, result, what + "transform block-diagonal in the batches");

    /* a U that couples batches is refused */
    if (nb > 1) {
      madness::Tensor<double> V = copy(U);
      V(0, N - 1) = 1.0;
      bool refused = false;
      try {
        CompressedEdge v2_e, t2_e;
        auto tt = mra::make_transform<T, NDIM>(fns, fns, K, device_matrix(V), v2_e, t2_e, "transform", keymap);
      } catch (const std::runtime_error&) {
        refused = true;
      }
      check(refused, what + "a transform that couples batches is refused", refused ? 0 : 1, 0);
    }
  }
}

int main(int argc, char** argv) {
  auto opt = mra::OptionParser(argc, argv);
  mra::size_type K = opt.parse("-K", 8);
  int log_precision = opt.parse("-p", 6);
  int cores = opt.parse("-c", -1);
  const double thresh = std::pow(10.0, -log_precision);

  mra::initialize(argc, argv, cores);

  madness::FunctionDefaults<3>::set_cubic_cell(-Length, Length);
  madness::FunctionDefaults<3>::set_k(K);
  madness::FunctionDefaults<3>::set_thresh(thresh);
  madness::FunctionDefaults<3>::set_refine(true);
  madness::FunctionDefaults<3>::set_autorefine(true);
  madness::FunctionDefaults<3>::set_initial_level(2);

  {
    madness::World world(SafeMPI::COMM_WORLD);
    const coord_t c0{0.0, 0.0, 0.0}, c1{0.7, -0.4, 0.2}, c2{-1.1, 0.5, 0.0}, c3{0.3, 1.2, -0.8};
    vec_t f = gaussians(world, {{40.0, c0}, {15.0, c1}, {80.0, c2}});
    vec_t g = gaussians(world, {{25.0, c1}, {60.0, c3}, {10.0, c0}, {120.0, c2}});
    vec_t h = gaussians(world, {{30.0, c3}, {90.0, c0}, {5.0, c2}});
    /* deeper than f near c3, shallower near c2 */
    real_function_t a = gaussian(world, 150.0, c3) + gaussian(world, 2.0, c0);

    test_inner(world, K, f, g, h);
    test_transform(world, K, f, thresh);
    test_function_vector(world, K, f);
    test_multiply_broadcast(world, K, a, f);
    test_square(world, K, f);
    test_multiply_compressed(world, K, a, f, h);
    test_derivative(world, K, f);
    test_gradient_compressed(world, K, f, "f");
    test_gradient_compressed(world, K, g, "g");
    {
      vec_t av = {a};
      test_gradient_compressed(world, K, av, "a");
    }
    test_concat(world, K, f, g);
    test_transform_edge(world, K, f);
    test_batched_function_vector(world, K);
    test_batched_vmra(world, K, f, {2, 1});
    test_batched_vmra(world, K, g, {1, 1, 1, 1});
    test_batched_vmra(world, K, g, {3, 1});
    test_batched_ops(world, K, a, f, {2, 1});
    test_batched_ops(world, K, a, g, {1, 1, 1, 1});
    test_batched_ops(world, K, a, g, {3, 1});

    if (ttg::default_execution_context().rank() == 0) {
      std::cout << (failures == 0 ? "All tests passed" : std::to_string(failures) + " test(s) failed") << std::endl;
    }
  }
  mra::finalize();
  return failures == 0 ? 0 : 1;
}
