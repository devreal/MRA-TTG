/**
 * The optimization of MADNESS's "new" orbital localization on the device, see
 * mra/linalg/localize.h. Compiled by nvcc only (a CUDA wrapper of this file, see
 * src/CMakeLists.txt); the host part of the iteration mirrors Localizer::localize_new.
 */

#include "mra/linalg/localize.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace mra::linalg {

  namespace {

    void check(cudaError_t err, const char* what) {
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("localize_new_device: ") + what + ": " + cudaGetErrorString(err));
      }
    }

    void check(cublasStatus_t st, const char* what) {
      if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("localize_new_device: ") + what + ": cuBLAS error "
                                 + std::to_string(int(st)));
      }
    }

    constexpr int reduce_threads = 256;

    /// sum over threads of a block (blockDim.x == reduce_threads), valid in thread 0
    __device__ double block_sum(double v, double* smem) {
      smem[threadIdx.x] = v;
      __syncthreads();
      for (int s = reduce_threads / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
      }
      return smem[0];
    }

    /// Q_ia = sum_{mu in block a} C_{i mu}^2 (Ct: nao x nmo, column major), one block per i
    __global__ void k_q(const double* Ct, int nao, int nmo, const int* bstart, const int* bsize, int nblocks,
                        double* Q) {
      const int i = blockIdx.x;
      const double* c = Ct + size_t(i) * nao;
      for (int a = threadIdx.x; a < nblocks; a += blockDim.x) {
        double q = 0.0;
        for (int mu = bstart[a], e = bstart[a] + bsize[a]; mu < e; ++mu) q += c[mu] * c[mu];
        Q[size_t(i) * nblocks + a] = q;
      }
    }

    /// A_{i mu} = C_{i mu} Q_{i a(mu)} (At like Ct)
    __global__ void k_a(const double* Ct, int nao, int nmo, const int* block, int nblocks, const double* Q,
                        double* At) {
      const size_t n = size_t(nao) * nmo;
      for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < n; k += size_t(gridDim.x) * blockDim.x) {
        const size_t i = k / nao, mu = k % nao;
        At[k] = Ct[k] * Q[i * nblocks + block[mu]];
      }
    }

    /// g_ij = -(M_ij - M_ji) (+ g0_ij, row major), all column major nmo x nmo
    __global__ void k_grad(const double* M, int n, const double* g0, double* g) {
      const size_t nn = size_t(n) * n;
      for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < nn; k += size_t(gridDim.x) * blockDim.x) {
        const size_t i = k % n, j = k / n;
        double v = -(M[k] - M[i * n + j]);
        if (g0) v += g0[i * n + j];
        g[k] = v;
      }
    }

    /// out[slot] = sum a_k b_k (b == nullptr: sum a_k^2), one block, deterministic
    __global__ void k_dot(const double* a, const double* b, size_t n, double* out) {
      __shared__ double smem[reduce_threads];
      double s = 0.0;
      for (size_t k = threadIdx.x; k < n; k += blockDim.x) s += a[k] * (b ? b[k] : a[k]);
      s = block_sum(s, smem);
      if (threadIdx.x == 0) *out = s;
    }

    /// *out = max |a_k|, one block
    __global__ void k_absmax(const double* a, size_t n, double* out) {
      __shared__ double smem[reduce_threads];
      double m = 0.0;
      for (size_t k = threadIdx.x; k < n; k += blockDim.x) m = fmax(m, fabs(a[k]));
      smem[threadIdx.x] = m;
      __syncthreads();
      for (int s = reduce_threads / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmax(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
      }
      if (threadIdx.x == 0) *out = smem[0];
    }

    /// y = a x + b z (z may be nullptr), elementwise
    __global__ void k_axpby(double a, const double* x, double b, const double* z, size_t n, double* y) {
      for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < n; k += size_t(gridDim.x) * blockDim.x)
        y[k] = a * x[k] + (z ? b * z[k] : 0.0);
    }

    /// Y = c1 X1 + c2 X2 + c3 X3 + c0 I (X2, X3 may be nullptr), n x n
    __global__ void k_poly(double c1, const double* X1, double c2, const double* X2, double c3, const double* X3,
                           double c0, int n, double* Y) {
      const size_t nn = size_t(n) * n;
      for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < nn; k += size_t(gridDim.x) * blockDim.x) {
        double v = c1 * X1[k];
        if (X2) v += c2 * X2[k];
        if (X3) v += c3 * X3[k];
        if (k % n == k / n) v += c0;
        Y[k] = v;
      }
    }

    /**
     * The host's power iteration for the 2-norm of A = s X (n x n, column major), from the
     * normalized start vector v: one block, vectors in global scratch (2n). *out = the norm.
     */
    __global__ void k_power(const double* X, double s, int n, double* v, double* w, double* out) {
      __shared__ double smem[reduce_threads];
      __shared__ double anorm_s;
      double prev = 0.0;
      for (int it = 0; it < 100; ++it) {
        /* w = A v */
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
          double t = 0.0;
          for (int k = 0; k < n; ++k) t += X[size_t(k) * n + i] * v[k];
          w[i] = s * t;
        }
        __syncthreads();
        /* xnew = A^T w, into the tail of w's scratch; x.trace(xnew) and |xnew| */
        double* xnew = w + n;
        double dot = 0.0, nrm = 0.0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
          double t = 0.0;
          for (int k = 0; k < n; ++k) t += X[size_t(i) * n + k] * w[k];
          t *= s;
          xnew[i] = t;
          dot += v[i] * t;
        }
        dot = block_sum(dot, smem);
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) nrm += xnew[i] * xnew[i];
        nrm = block_sum(nrm, smem);
        if (threadIdx.x == 0) anorm_s = sqrt(fabs(dot));
        __syncthreads();
        const double anorm = anorm_s;
        const double err = fabs(prev - anorm) / anorm;
        if (err < 0.01) break;
        const double inv = 1.0 / sqrt(nrm);
        for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = xnew[i] * inv;
        prev = anorm;
        __syncthreads();
      }
      if (threadIdx.x == 0) *out = anorm_s;
    }

    unsigned grid_for(size_t n) { return unsigned(std::min<size_t>((n + 255) / 256, 4096)); }

    /// device memory of the optimization, released on destruction
    struct Workspace {
      std::vector<void*> ptrs;
      ~Workspace() { for (void* p : ptrs) cudaFree(p); }
      template <typename T>
      T* alloc(size_t n) {
        void* p = nullptr;
        check(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
        ptrs.push_back(p);
        return static_cast<T*>(p);
      }
    };

  } // namespace

  LocalizeNewStats localize_new_device(int nmo, int nao, const double* C, const int* block, int nblocks,
                                       double thresh, int maxiter, const double* g0,
                                       const std::function<void(double*, int)>& random, double* U, bool print) {
    LocalizeNewStats stats;
    const size_t nn = size_t(nmo) * nmo, nc = size_t(nao) * nmo;

    /* the blocks as ranges (contiguous, as Localizer::prepare_new_basis makes them) */
    std::vector<int> bstart(nblocks, nao), bsize(nblocks, 0);
    for (int mu = 0; mu < nao; ++mu) {
      const int a = block[mu];
      if (a < 0 || a >= nblocks) throw std::invalid_argument("localize_new_device: block out of range");
      if (bsize[a] > 0 && bstart[a] + bsize[a] != mu)
        throw std::invalid_argument("localize_new_device: the blocks must be contiguous");
      bstart[a] = std::min(bstart[a], mu);
      ++bsize[a];
    }

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cublasHandle_t h;
    check(cublasCreate(&h), "cublasCreate");
    check(cublasSetStream(h, stream), "cublasSetStream");
    struct Release {
      cudaStream_t s; cublasHandle_t h;
      ~Release() { cublasDestroy(h); cudaStreamDestroy(s); }
    } release{stream, h};

    Workspace ws;
    double* Ct    = ws.alloc<double>(nc);  // C^T: nao x nmo, column major (C row major)
    double* Ct2   = ws.alloc<double>(nc);  // the next C
    double* newCt = ws.alloc<double>(nc);  // C at the trial step
    double* At    = ws.alloc<double>(nc);
    double* Q     = ws.alloc<double>(size_t(nmo) * nblocks);
    int* dblock   = ws.alloc<int>(nao);
    int* dbstart  = ws.alloc<int>(nblocks);
    int* dbsize   = ws.alloc<int>(nblocks);
    double* M     = ws.alloc<double>(nn);
    double* g     = ws.alloc<double>(nn);
    double* gprev = ws.alloc<double>(nn);
    double* x     = ws.alloc<double>(nn);
    double* xprev = ws.alloc<double>(nn);
    double* dU    = ws.alloc<double>(nn);
    double* Ud    = ws.alloc<double>(nn);  // U, column major
    double* Ud2   = ws.alloc<double>(nn);
    double* B     = ws.alloc<double>(nn);
    double* B2    = ws.alloc<double>(nn);
    double* B4    = ws.alloc<double>(nn);
    double* B6    = ws.alloc<double>(nn);
    double* P     = ws.alloc<double>(nn);
    double* E2    = ws.alloc<double>(nn);
    double* g0d   = g0 ? ws.alloc<double>(nn) : nullptr;
    double* pv    = ws.alloc<double>(3 * size_t(nmo));  // power iteration: v, w, xnew
    double* sc    = ws.alloc<double>(8);               // scalars read back
    std::vector<double> hv(nmo);

    check(cudaMemcpyAsync(Ct, C, nc * sizeof(double), cudaMemcpyHostToDevice, stream), "copy C");
    check(cudaMemcpyAsync(dblock, block, nao * sizeof(int), cudaMemcpyHostToDevice, stream), "copy blocks");
    check(cudaMemcpyAsync(dbstart, bstart.data(), nblocks * sizeof(int), cudaMemcpyHostToDevice, stream), "copy");
    check(cudaMemcpyAsync(dbsize, bsize.data(), nblocks * sizeof(int), cudaMemcpyHostToDevice, stream), "copy");
    if (g0) check(cudaMemcpyAsync(g0d, g0, nn * sizeof(double), cudaMemcpyHostToDevice, stream), "copy g0");
    check(cudaMemsetAsync(Ud, 0, nn * sizeof(double), stream), "memset");
    k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, Ud, 0.0, nullptr, 0.0, nullptr, 1.0, nmo, Ud);  // U = I

    auto gemm = [&](cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, double alpha, const double* A,
                    int lda, const double* Bm, int ldb, double beta, double* Cm, int ldc) {
      check(cublasDgemm(h, ta, tb, m, n, k, &alpha, A, lda, Bm, ldb, &beta, Cm, ldc), "cublasDgemm");
    };
    auto readback = [&](double* host, int n) {
      check(cudaMemcpyAsync(host, sc, n * sizeof(double), cudaMemcpyDeviceToHost, stream), "copy scalars");
      check(cudaStreamSynchronize(stream), "sync");
    };

    /* W and the gradient (into g) at the coefficients ct; sc[0] = W */
    auto makeGW = [&](const double* ct, const double* add) {
      k_q<<<nmo, 128, 0, stream>>>(ct, nao, nmo, dbstart, dbsize, nblocks, Q);
      k_dot<<<1, reduce_threads, 0, stream>>>(Q, nullptr, size_t(nmo) * nblocks, sc + 0);
      k_a<<<grid_for(nc), 256, 0, stream>>>(ct, nao, nmo, dblock, nblocks, Q, At);
      gemm(CUBLAS_OP_T, CUBLAS_OP_N, nmo, nmo, nao, 1.0, At, nao, ct, nao, 0.0, M, nmo);  // M = A C^T
      k_grad<<<grid_for(nn), 256, 0, stream>>>(M, nmo, add, g);
    };

    /* dU = exp(mu X), as Localizer::matrix_exponential */
    auto expm = [&](const double* X, double mu) {
      random(hv.data(), nmo);
      double nrm = 0.0;
      for (double t : hv) nrm += t * t;
      nrm = std::sqrt(nrm);
      for (double& t : hv) t /= nrm;
      check(cudaMemcpyAsync(pv, hv.data(), nmo * sizeof(double), cudaMemcpyHostToDevice, stream), "copy v");
      k_power<<<1, reduce_threads, 0, stream>>>(X, mu, nmo, pv, pv + nmo, sc + 7);
      double anorm;
      check(cudaMemcpyAsync(&anorm, sc + 7, sizeof(double), cudaMemcpyDeviceToHost, stream), "copy anorm");
      check(cudaStreamSynchronize(stream), "sync");
      int n = 0;
      double scale = 1.0;
      while (anorm * scale > 0.089) { ++n; scale *= 0.5; }
      const double s = mu * scale;
      k_axpby<<<grid_for(nn), 256, 0, stream>>>(s, X, 0.0, nullptr, nn, B);  // B = A 2^-n
      double* E = dU;
      if (anorm > 0.24e-1 || anorm > 0.26e-2 || anorm > 0.18e-4) {
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, B, nmo, B, nmo, 0.0, B2, nmo);
        const bool b4 = anorm > 0.26e-2, b6 = anorm > 0.24e-1;
        if (b4) gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, B2, nmo, B2, nmo, 0.0, B4, nmo);
        if (b6) gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, B4, nmo, B2, nmo, 0.0, B6, nmo);
        /* E = I + B (B6 + 42 B4 + 840 B2 + 5040 I)/5040 + B2 (B6 + 56 B4 + 1680 B2 + 20160 I)/40320,
         * without the terms of B6 (and B4) below the thresholds */
        if (b6) k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, B6, 42.0, B4, 840.0, B2, 5040.0, nmo, P);
        else if (b4) k_poly<<<grid_for(nn), 256, 0, stream>>>(42.0, B4, 840.0, B2, 0.0, nullptr, 5040.0, nmo, P);
        else k_poly<<<grid_for(nn), 256, 0, stream>>>(840.0, B2, 0.0, nullptr, 0.0, nullptr, 5040.0, nmo, P);
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0 / 5040., B, nmo, P, nmo, 0.0, E, nmo);
        if (b6) k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, B6, 56.0, B4, 1680.0, B2, 20160.0, nmo, P);
        else if (b4) k_poly<<<grid_for(nn), 256, 0, stream>>>(56.0, B4, 1680.0, B2, 0.0, nullptr, 20160.0, nmo, P);
        else k_poly<<<grid_for(nn), 256, 0, stream>>>(1680.0, B2, 0.0, nullptr, 0.0, nullptr, 20160.0, nmo, P);
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0 / 40320., B2, nmo, P, nmo, 1.0, E, nmo);
        k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, E, 0.0, nullptr, 0.0, nullptr, 1.0, nmo, E);
      } else if (anorm > 4.5e-8) {
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, B, nmo, B, nmo, 0.0, B2, nmo);
        k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, B, 0.5, B2, 0.0, nullptr, 1.0, nmo, E);
      } else {
        k_poly<<<grid_for(nn), 256, 0, stream>>>(1.0, B, 0.0, nullptr, 0.0, nullptr, 1.0, nmo, E);
      }
      /* square n times, ending in dU */
      double* cur = E;
      double* other = E2;
      while (n--) {
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, cur, nmo, cur, nmo, 0.0, other, nmo);
        std::swap(cur, other);
      }
      if (cur != dU) check(cudaMemcpyAsync(dU, cur, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy");
    };

    bool rprev = true;
    const long N = (long(nmo) * (nmo - 1)) / 2;
    double hs[8];
    int iter = 0;
    for (; iter < maxiter; ++iter) {
      makeGW(Ct, (g0 && iter == 0) ? g0d : nullptr);
      /* W, max|g|, g.g, g.gprev, gprev.gprev, xprev.g */
      k_absmax<<<1, reduce_threads, 0, stream>>>(g, nn, sc + 1);
      k_dot<<<1, reduce_threads, 0, stream>>>(g, nullptr, nn, sc + 2);
      if (!rprev) {
        k_dot<<<1, reduce_threads, 0, stream>>>(g, gprev, nn, sc + 3);
        k_dot<<<1, reduce_threads, 0, stream>>>(gprev, nullptr, nn, sc + 4);
        k_dot<<<1, reduce_threads, 0, stream>>>(xprev, g, nn, sc + 5);
      }
      readback(hs, 6);
      const double W = hs[0], maxg = hs[1];
      stats.W = W;
      stats.maxg = maxg;
      if (print) std::printf("iteration %d W=%.8f maxg=%.2e\n", iter, W, maxg);
      if (maxg < thresh) break;

      /* the search direction, conjugate to the previous one after a line search */
      double dxgrad;
      if (!rprev) {
        const double gamma = (hs[2] - hs[3]) / hs[4];
        k_axpby<<<grid_for(nn), 256, 0, stream>>>(1.0, g, gamma, xprev, nn, x);
        dxgrad = 2.0 * (hs[2] + gamma * hs[5]);
      } else {
        check(cudaMemcpyAsync(x, g, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy");
        dxgrad = 2.0 * hs[2];
      }
      rprev = false;
      if (dxgrad < 0 || (N > 0 && ((iter + 1) % N) == 0)) {
        check(cudaMemcpyAsync(x, g, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy");
        dxgrad = 2.0 * hs[2];
      }
      check(cudaMemcpyAsync(xprev, x, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy");
      check(cudaMemcpyAsync(gprev, g, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy");

      /* the trial step and the gradient there */
      double mu = 0.05 / std::max(0.1, maxg);
      expm(x, mu);
      gemm(CUBLAS_OP_N, CUBLAS_OP_N, nao, nmo, nmo, 1.0, Ct, nao, dU, nmo, 0.0, newCt, nao);  // (dU^T C)^T
      makeGW(newCt, nullptr);
      k_dot<<<1, reduce_threads, 0, stream>>>(x, g, nn, sc + 6);
      double ht[7];
      readback(ht, 7);
      const double dxgnew = 2.0 * ht[6];

      if (g0 && iter == 0) {
        rprev = true;  // the gradient was not the real one
      } else {
        double hess = (dxgnew - dxgrad) / mu;
        if (hess >= 0) {
          hess = -2.0 * dxgrad;
          rprev = true;
        }
        double mu2 = -dxgrad / hess;
        if (mu2 * maxg > 0.25) {
          mu2 = 0.25 / maxg;
          rprev = true;
        }
        mu = mu2;
      }

      expm(x, mu);
      gemm(CUBLAS_OP_N, CUBLAS_OP_N, nmo, nmo, nmo, 1.0, Ud, nmo, dU, nmo, 0.0, Ud2, nmo);   // U dU
      std::swap(Ud, Ud2);
      gemm(CUBLAS_OP_N, CUBLAS_OP_N, nao, nmo, nmo, 1.0, Ct, nao, dU, nmo, 0.0, Ct2, nao);   // dU^T C
      std::swap(Ct, Ct2);
    }
    stats.iterations = iter + 1;

    /* U, column major on the device, row major out */
    std::vector<double> u(nn);
    check(cudaMemcpyAsync(u.data(), Ud, nn * sizeof(double), cudaMemcpyDeviceToHost, stream), "copy U");
    check(cudaStreamSynchronize(stream), "sync");
    for (int i = 0; i < nmo; ++i)
      for (int j = 0; j < nmo; ++j) U[size_t(i) * nmo + j] = u[size_t(j) * nmo + i];
    return stats;
  }

} // namespace mra::linalg
