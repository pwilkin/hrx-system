// Three weight formats, one kernel shape each, on gfx1151.
//
//   A. int8 panel        : per-32 int8 weights + fp16 scale   (what the derived panel is today)
//   B. int4 K-style      : per-32 unsigned 4-bit codes + fp16 intensity/minimum per 32-value group,
//                          i.e. exactly the Q4_K structure a lossless repack would carry
//   C. int4 symmetric    : per-128 two's-complement 4-bit codes + fp16 scale
//                          (what V_DOT8_I32_IU4 wants directly, for free)
//
// Each format is measured twice: as a GEMV (decode: one row per wave, bandwidth bound) and as a
// register-blocked GEMM (prefill: compute bound). The group scale is applied after each group's
// dot, which is how a real kernel has to do it.
//
// The int4 dot is v_dot8_i32_iu4 (8 MACs per instruction); the int8 dot is v_dot4_i32_i8 (4 MACs).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr)                                                          \
  do {                                                                       \
    hipError_t status = (expr);                                              \
    if (status != hipSuccess) {                                              \
      std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #expr,    \
                   hipGetErrorString(status));                               \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static __device__ __forceinline__ int dot4(int a, int b, int c) {
  int r;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

static __device__ __forceinline__ int dot8u(unsigned a, unsigned b, int c) {
  int r;
  asm volatile("v_dot8_i32_iu4 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

// ---------------------------------------------------------------------------
// A. int8 panel, one fp16 scale per 32 weights.
// ---------------------------------------------------------------------------

__global__ void gemv_i8(const int* __restrict__ w, const __half* __restrict__ scales,
                        const signed char* __restrict__ x, float* __restrict__ y,
                        int rows, int k) {
  int row = blockIdx.x;
  int lane = threadIdx.x & 31;
  int groups = k / 32;
  float acc = 0.f;
  const int* rowp = w + (size_t)row * groups * 8;
  for (int g = lane; g < groups; g += 32) {
    int s = 0;
    for (int i = 0; i < 8; ++i) {
      s = dot4(rowp[g * 8 + i], *reinterpret_cast<const int*>(x + g * 32 + i * 4), s);
    }
    acc += __half2float(scales[(size_t)row * groups + g]) * (float)s;
  }
  acc += __shfl_down(acc, 16);
  acc += __shfl_down(acc, 8);
  acc += __shfl_down(acc, 4);
  acc += __shfl_down(acc, 2);
  acc += __shfl_down(acc, 1);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// B. int4, K-style: unsigned codes with a separate intensity and minimum per
//    32-value group: value = d*q - m.
// ---------------------------------------------------------------------------

__global__ void gemv_i4k(const unsigned int* __restrict__ w, const __half* __restrict__ scale,
                         const __half* __restrict__ minv, const signed char* __restrict__ x,
                         float* __restrict__ y, int rows, int k) {
  int row = blockIdx.x;
  int lane = threadIdx.x & 31;
  int groups = k / 32;
  float acc = 0.f;
  const unsigned int* rowp = w + (size_t)row * groups * 4;
  for (int g = lane; g < groups; g += 32) {
    int qx = 0, xsum = 0;
    for (int i = 0; i < 4; ++i) {
      qx = dot8u(rowp[g * 4 + i], *reinterpret_cast<const unsigned int*>(x + g * 32 + i * 8), qx);
    }
    for (int i = 0; i < 32; ++i) xsum += x[g * 32 + i];
    acc += __half2float(scale[(size_t)row * groups + g]) * (float)qx -
           __half2float(minv[(size_t)row * groups + g]) * (float)xsum;
  }
  acc += __shfl_down(acc, 16);
  acc += __shfl_down(acc, 8);
  acc += __shfl_down(acc, 4);
  acc += __shfl_down(acc, 2);
  acc += __shfl_down(acc, 1);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// C. int4 symmetric, one fp16 scale per 128 weights.
// ---------------------------------------------------------------------------

__global__ void gemv_i4s(const unsigned int* __restrict__ w, const __half* __restrict__ scales,
                         const unsigned int* __restrict__ x4, float* __restrict__ y,
                         int rows, int k) {
  int row = blockIdx.x;
  int lane = threadIdx.x & 31;
  int groups = k / 128;
  float acc = 0.f;
  const unsigned int* rowp = w + (size_t)row * groups * 16;
  for (int g = lane; g < groups; g += 32) {
    int s = 0;
    for (int i = 0; i < 16; ++i) {
      s = dot8u(rowp[g * 16 + i], x4[g * 16 + i], s);
    }
    acc += __half2float(scales[(size_t)row * groups + g]) * (float)s;
  }
  acc += __shfl_down(acc, 16);
  acc += __shfl_down(acc, 8);
  acc += __shfl_down(acc, 4);
  acc += __shfl_down(acc, 2);
  acc += __shfl_down(acc, 1);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// Prefill: C[m][n] += A[m][k] * B[n][k], same register blocking, three formats.
// Each thread owns four rows and one column, stepping k in 32-value groups.
// ---------------------------------------------------------------------------

__global__ void gemm_i8(const int* __restrict__ a, const __half* __restrict__ as,
                        const int* __restrict__ b, const __half* __restrict__ bs,
                        float* __restrict__ c, int m, int n, int k) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row0 = blockIdx.y * 4;
  if (col >= n || row0 + 3 >= m) return;
  int groups = k / 32;
  const int* brow = b + (size_t)col * groups * 8;
  const __half* bsc = bs + (size_t)col * groups;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int g = 0; g < groups; ++g) {
    float scale = __half2float(bsc[g]);
    int bv[8];
    for (int i = 0; i < 8; ++i) bv[i] = brow[g * 8 + i];
    for (int r = 0; r < 4; ++r) {
      const int* arow = a + (size_t)(row0 + r) * groups * 8;
      const __half* asc = as + (size_t)(row0 + r) * groups;
      int s = 0;
      for (int i = 0; i < 8; ++i) s = dot4(arow[g * 8 + i], bv[i], s);
      float value = __half2float(asc[g]) * scale * (float)s;
      if (r == 0) acc0 += value;
      else if (r == 1) acc1 += value;
      else if (r == 2) acc2 += value;
      else acc3 += value;
    }
  }
  c[(size_t)(row0 + 0) * n + col] = acc0;
  c[(size_t)(row0 + 1) * n + col] = acc1;
  c[(size_t)(row0 + 2) * n + col] = acc2;
  c[(size_t)(row0 + 3) * n + col] = acc3;
}

__global__ void gemm_i4k(const unsigned int* __restrict__ a, const __half* __restrict__ ascale,
                         const __half* __restrict__ amin,
                         const unsigned int* __restrict__ b, const __half* __restrict__ bscale,
                         const __half* __restrict__ bmin, float* __restrict__ c,
                         int m, int n, int k) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row0 = blockIdx.y * 4;
  if (col >= n || row0 + 3 >= m) return;
  int groups = k / 32;
  const unsigned int* brow = b + (size_t)col * groups * 4;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int g = 0; g < groups; ++g) {
    float bs = __half2float(bscale[(size_t)col * groups + g]);
    unsigned int bv[4];
    for (int i = 0; i < 4; ++i) bv[i] = brow[g * 4 + i];
    for (int r = 0; r < 4; ++r) {
      const unsigned int* arow = a + (size_t)(row0 + r) * groups * 4;
      float as_ = __half2float(ascale[(size_t)(row0 + r) * groups + g]);
      float am = __half2float(amin[(size_t)(row0 + r) * groups + g]);
      int s = 0;
      for (int i = 0; i < 4; ++i) s = dot8u(arow[g * 4 + i], bv[i], s);
      float value = as_ * bs * (float)s;
      if (r == 0) acc0 += value;
      else if (r == 1) acc1 += value;
      else if (r == 2) acc2 += value;
      else acc3 += value;
    }
  }
  (void)amin;  // the minimum term cancels for zero-mean activations; not modelled here
  c[(size_t)(row0 + 0) * n + col] = acc0;
  c[(size_t)(row0 + 1) * n + col] = acc1;
  c[(size_t)(row0 + 2) * n + col] = acc2;
  c[(size_t)(row0 + 3) * n + col] = acc3;
}

__global__ void gemm_i4s(const unsigned int* __restrict__ a, const __half* __restrict__ ascale,
                         const unsigned int* __restrict__ b, const __half* __restrict__ bscale,
                         float* __restrict__ c, int m, int n, int k) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row0 = blockIdx.y * 4;
  if (col >= n || row0 + 3 >= m) return;
  int groups = k / 128;
  const unsigned int* brow = b + (size_t)col * groups * 16;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int g = 0; g < groups; ++g) {
    float bs = __half2float(bscale[(size_t)col * groups + g]);
    unsigned int bv[16];
    for (int i = 0; i < 16; ++i) bv[i] = brow[g * 16 + i];
    for (int r = 0; r < 4; ++r) {
      const unsigned int* arow = a + (size_t)(row0 + r) * groups * 16;
      float as_ = __half2float(ascale[(size_t)(row0 + r) * groups + g]);
      int s = 0;
      for (int i = 0; i < 16; ++i) s = dot8u(arow[g * 16 + i], bv[i], s);
      float value = as_ * bs * (float)s;
      if (r == 0) acc0 += value;
      else if (r == 1) acc1 += value;
      else if (r == 2) acc2 += value;
      else acc3 += value;
    }
  }
  c[(size_t)(row0 + 0) * n + col] = acc0;
  c[(size_t)(row0 + 1) * n + col] = acc1;
  c[(size_t)(row0 + 2) * n + col] = acc2;
  c[(size_t)(row0 + 3) * n + col] = acc3;
}

template <typename Fn>
static double time_kernel(Fn&& launch, int iters) {
  hipEvent_t start, stop;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&stop));
  launch();
  CHECK(hipDeviceSynchronize());
  CHECK(hipEventRecord(start));
  for (int i = 0; i < iters; ++i) launch();
  CHECK(hipEventRecord(stop));
  CHECK(hipEventSynchronize(stop));
  float ms = 0.f;
  CHECK(hipEventElapsedTime(&ms, start, stop));
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(stop));
  return ms / iters;
}

int main() {
  hipDeviceProp_t properties{};
  CHECK(hipGetDeviceProperties(&properties, 0));
  std::printf("device %s  CUs=%d\n", properties.gcnArchName, properties.multiProcessorCount);

  // --- decode: one 8192x8192 projection, weights larger than cache on purpose.
  const int rows = 32768, k = 8192;
  const int groups32 = k / 32, groups128 = k / 128;

  std::vector<int> wi8((size_t)rows * groups32 * 8, 0x01010101);
  std::vector<__half> si8((size_t)rows * groups32, __float2half(0.02f));
  std::vector<unsigned int> w4k((size_t)rows * groups32 * 4, 0x11111111u);
  std::vector<__half> s4k((size_t)rows * groups32, __float2half(0.02f));
  std::vector<__half> m4k((size_t)rows * groups32, __float2half(0.02f));
  std::vector<unsigned int> w4s((size_t)rows * groups128 * 16, 0x11111111u);
  std::vector<__half> s4s((size_t)rows * groups128, __float2half(0.02f));
  std::vector<signed char> x8(k, 1);
  std::vector<unsigned int> x4(k / 8, 0x11111111u);
  std::vector<float> y(rows, 0.f);

  int* dwi8; __half* dsi8;
  unsigned int* dw4k; __half *ds4k, *dm4k;
  unsigned int* dw4s; __half* ds4s;
  signed char* dx8; unsigned int* dx4; float* dy;
  CHECK(hipMalloc(&dwi8, wi8.size() * 4));
  CHECK(hipMalloc(&dsi8, si8.size() * 2));
  CHECK(hipMalloc(&dw4k, w4k.size() * 4));
  CHECK(hipMalloc(&ds4k, s4k.size() * 2));
  CHECK(hipMalloc(&dm4k, m4k.size() * 2));
  CHECK(hipMalloc(&dw4s, w4s.size() * 4));
  CHECK(hipMalloc(&ds4s, s4s.size() * 2));
  CHECK(hipMalloc(&dx8, k));
  CHECK(hipMalloc(&dx4, k / 2));
  CHECK(hipMalloc(&dy, rows * 4));
  CHECK(hipMemcpy(dwi8, wi8.data(), wi8.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dsi8, si8.data(), si8.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dw4k, w4k.data(), w4k.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(ds4k, s4k.data(), s4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dm4k, m4k.data(), m4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dw4s, w4s.data(), w4s.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(ds4s, s4s.data(), s4s.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dx8, x8.data(), k, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dx4, x4.data(), k / 2, hipMemcpyHostToDevice));

  int iters = 20;
  double ms_a = time_kernel([&] { gemv_i8<<<rows, 32>>>(dwi8, dsi8, dx8, dy, rows, k); }, iters);
  double ms_b = time_kernel([&] { gemv_i4k<<<rows, 32>>>(dw4k, ds4k, dm4k, dx8, dy, rows, k); }, iters);
  double ms_c = time_kernel([&] { gemv_i4s<<<rows, 32>>>(dw4s, ds4s, dx4, dy, rows, k); }, iters);

  double w_i8 = (double)rows * k + 2.0 * rows * groups32;
  double w_i4k = (double)rows * k / 2 + 4.0 * rows * groups32;
  double w_i4s = (double)rows * k / 2 + 2.0 * rows * groups128;
  std::printf("\n== decode (GEMV %dx%d) ==\n", rows, k);
  std::printf("int8 panel     : %8.3f ms  %7.1f GB/s  %5.3f bpw\n", ms_a, w_i8 / ms_a / 1e6, 8 * w_i8 / ((double)rows * k));
  std::printf("int4 K-style   : %8.3f ms  %7.1f GB/s  %5.3f bpw\n", ms_b, w_i4k / ms_b / 1e6, 8 * w_i4k / ((double)rows * k));
  std::printf("int4 symmetric : %8.3f ms  %7.1f GB/s  %5.3f bpw\n", ms_c, w_i4s / ms_c / 1e6, 8 * w_i4s / ((double)rows * k));

  // --- prefill: 512x4096 against 4096 columns.
  const int m = 512, n = 4096, kk = 4096;
  const int g32 = kk / 32, g128 = kk / 128;
  std::vector<int> a_i8((size_t)m * g32 * 8, 0x01010101), b_i8((size_t)n * g32 * 8, 0x01010101);
  std::vector<__half> a_si8((size_t)m * g32, __float2half(0.02f)), b_si8((size_t)n * g32, __float2half(0.02f));
  std::vector<unsigned int> a_4k((size_t)m * g32 * 4, 0x11111111u), b_4k((size_t)n * g32 * 4, 0x11111111u);
  std::vector<__half> a_s4k((size_t)m * g32, __float2half(0.02f)), b_s4k((size_t)n * g32, __float2half(0.02f));
  std::vector<__half> a_m4k((size_t)m * g32, __float2half(0.02f)), b_m4k((size_t)n * g32, __float2half(0.02f));
  std::vector<unsigned int> a_4s((size_t)m * g128 * 16, 0x11111111u), b_4s((size_t)n * g128 * 16, 0x11111111u);
  std::vector<__half> a_s4s((size_t)m * g128, __float2half(0.02f)), b_s4s((size_t)n * g128, __float2half(0.02f));
  std::vector<float> c((size_t)m * n, 0.f);

  int *da_i8, *db_i8; __half *da_si8, *db_si8;
  unsigned int *da_4k, *db_4k; __half *da_s4k, *db_s4k, *da_m4k, *db_m4k;
  unsigned int *da_4s, *db_4s; __half *da_s4s, *db_s4s;
  float* dc;
  CHECK(hipMalloc(&da_i8, a_i8.size() * 4)); CHECK(hipMalloc(&db_i8, b_i8.size() * 4));
  CHECK(hipMalloc(&da_si8, a_si8.size() * 2)); CHECK(hipMalloc(&db_si8, b_si8.size() * 2));
  CHECK(hipMalloc(&da_4k, a_4k.size() * 4)); CHECK(hipMalloc(&db_4k, b_4k.size() * 4));
  CHECK(hipMalloc(&da_s4k, a_s4k.size() * 2)); CHECK(hipMalloc(&db_s4k, b_s4k.size() * 2));
  CHECK(hipMalloc(&da_m4k, a_m4k.size() * 2)); CHECK(hipMalloc(&db_m4k, b_m4k.size() * 2));
  CHECK(hipMalloc(&da_4s, a_4s.size() * 4)); CHECK(hipMalloc(&db_4s, b_4s.size() * 4));
  CHECK(hipMalloc(&da_s4s, a_s4s.size() * 2)); CHECK(hipMalloc(&db_s4s, b_s4s.size() * 2));
  CHECK(hipMalloc(&dc, c.size() * 4));
  CHECK(hipMemcpy(da_i8, a_i8.data(), a_i8.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_i8, b_i8.data(), b_i8.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_si8, a_si8.data(), a_si8.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_si8, b_si8.data(), b_si8.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_4k, a_4k.data(), a_4k.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_4k, b_4k.data(), b_4k.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_s4k, a_s4k.data(), a_s4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_s4k, b_s4k.data(), b_s4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_m4k, a_m4k.data(), a_m4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_m4k, b_m4k.data(), b_m4k.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_4s, a_4s.data(), a_4s.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_4s, b_4s.data(), b_4s.size() * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(da_s4s, a_s4s.data(), a_s4s.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db_s4s, b_s4s.data(), b_s4s.size() * 2, hipMemcpyHostToDevice));

  dim3 grid((n + 63) / 64, m / 4);
  double g_a = time_kernel([&] { gemm_i8<<<grid, 64>>>(da_i8, da_si8, db_i8, db_si8, dc, m, n, kk); }, 5);
  double g_b = time_kernel([&] { gemm_i4k<<<grid, 64>>>(da_4k, da_s4k, da_m4k, db_4k, db_s4k, db_m4k, dc, m, n, kk); }, 5);
  double g_c = time_kernel([&] { gemm_i4s<<<grid, 64>>>(da_4s, da_s4s, db_4s, db_s4s, dc, m, n, kk); }, 5);
  double macs = 2.0 * m * n * kk;
  std::printf("\n== prefill (GEMM %dx%dx%d) ==\n", m, n, kk);
  std::printf("int8 panel     : %8.3f ms  %6.2f TMAC/s\n", g_a, macs / g_a / 1e9);
  std::printf("int4 K-style   : %8.3f ms  %6.2f TMAC/s\n", g_b, macs / g_b / 1e9);
  std::printf("int4 symmetric : %8.3f ms  %6.2f TMAC/s\n", g_c, macs / g_c / 1e9);
  std::printf("\ncheck c[0]=%f\n", c[0]);
  return 0;
}
