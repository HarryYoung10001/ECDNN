#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define HAS_GNU_X86_SIMD 1
#else
#define HAS_GNU_X86_SIMD 0
#endif

using Matrix = std::vector<int>;
using GemmFn = void (*)(const Matrix &, const Matrix &, Matrix &, int, int, int);

struct GemmAlgorithm {
  const char *name;
  GemmFn fn;
};

struct Options {
  bool smoke = false;
  bool q1 = false;
  bool q2 = false;
  bool q3 = false;
  int repeat = 32;
  int i = 512;
  int j = 512;
  int k = 512;
};

struct ConvParams {
  int batch = 1;
  int height = 56;
  int width = 56;
  int in_channels = 3;
  int out_channels = 64;
  int kernel = 3;
  int stride = 1;
  int padding = 0;
};

inline int idx2(int row, int col, int cols) { return row * cols + col; }

double now_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void fill_matrix(Matrix &m, int rows, int cols, int seed) {
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      m[idx2(r, c, cols)] = ((r * 13 + c * 7 + seed * 11) % 5) - 2;
    }
  }
}

void check_equal(const Matrix &actual, const Matrix &expected,
                 const std::string &name) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(name + " size mismatch");
  }

  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected[i]) {
      std::ostringstream oss;
      oss << name << " mismatch at linear index " << i << ": expected "
          << expected[i] << ", got " << actual[i];
      throw std::runtime_error(oss.str());
    }
  }
}

void matmul_ijk(const Matrix &A, const Matrix &B, Matrix &C, int I, int J,
                int K) {
  std::fill(C.begin(), C.end(), 0);
  for (int i = 0; i < I; ++i) {
    for (int j = 0; j < J; ++j) {
      for (int k = 0; k < K; ++k) {
        C[idx2(i, j, J)] += A[idx2(i, k, K)] * B[idx2(k, j, J)];
      }
    }
  }
}

void matmul_ikj(const Matrix &A, const Matrix &B, Matrix &C, int I, int J,
                int K) {
  std::fill(C.begin(), C.end(), 0);
  for (int i = 0; i < I; ++i) {
    for (int k = 0; k < K; ++k) {
      const int a = A[idx2(i, k, K)];
      for (int j = 0; j < J; ++j) {
        C[idx2(i, j, J)] += a * B[idx2(k, j, J)];
      }
    }
  }
}

void matmul_AT(const Matrix &A, const Matrix &B, Matrix &C, int I, int J,
               int K) {
  Matrix AT(K * I);
  for (int i = 0; i < I; ++i) {
    for (int k = 0; k < K; ++k) {
      AT[idx2(k, i, I)] = A[idx2(i, k, K)];
    }
  }

  std::fill(C.begin(), C.end(), 0);
  for (int i = 0; i < I; ++i) {
    for (int j = 0; j < J; ++j) {
      for (int k = 0; k < K; ++k) {
        C[idx2(i, j, J)] += AT[idx2(k, i, I)] * B[idx2(k, j, J)];
      }
    }
  }
}

void matmul_BT(const Matrix &A, const Matrix &B, Matrix &C, int I, int J,
               int K) {
  Matrix BT(J * K);
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < J; ++j) {
      BT[idx2(j, k, K)] = B[idx2(k, j, J)];
    }
  }

  std::fill(C.begin(), C.end(), 0);
  for (int i = 0; i < I; ++i) {
    for (int j = 0; j < J; ++j) {
      for (int k = 0; k < K; ++k) {
        C[idx2(i, j, J)] += A[idx2(i, k, K)] * BT[idx2(j, k, K)];
      }
    }
  }
}

bool cpu_supports_avx2() {
#if HAS_GNU_X86_SIMD
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

#if HAS_GNU_X86_SIMD
__attribute__((target("avx2"))) int dot_product_avx2(const int *a,
                                                     const int *b, int K) {
  __m256i sum_vec = _mm256_setzero_si256();
  int k = 0;
  for (; k + 7 < K; k += 8) {
    const __m256i va =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + k));
    const __m256i vb =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + k));
    sum_vec = _mm256_add_epi32(sum_vec, _mm256_mullo_epi32(va, vb));
  }

  alignas(32) int lane_sum[8];
  _mm256_store_si256(reinterpret_cast<__m256i *>(lane_sum), sum_vec);
  int sum = lane_sum[0] + lane_sum[1] + lane_sum[2] + lane_sum[3] +
            lane_sum[4] + lane_sum[5] + lane_sum[6] + lane_sum[7];
  for (; k < K; ++k) {
    sum += a[k] * b[k];
  }
  return sum;
}
#endif

void matmul_BT_simd(const Matrix &A, const Matrix &B, Matrix &C, int I, int J,
                    int K) {
#if HAS_GNU_X86_SIMD
  static const bool has_avx2 = cpu_supports_avx2();
  if (!has_avx2) {
    matmul_BT(A, B, C, I, J, K);
    return;
  }

  Matrix BT(J * K);
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < J; ++j) {
      BT[idx2(j, k, K)] = B[idx2(k, j, J)];
    }
  }

  for (int i = 0; i < I; ++i) {
    const int *a_row = &A[idx2(i, 0, K)];
    for (int j = 0; j < J; ++j) {
      const int *bt_row = &BT[idx2(j, 0, K)];
      C[idx2(i, j, J)] = dot_product_avx2(a_row, bt_row, K);
    }
  }
#else
  matmul_BT(A, B, C, I, J, K);
#endif
}

void matmul_ijk_write_cached(const Matrix &A, const Matrix &B, Matrix &C, int I,
                             int J, int K) {
  for (int i = 0; i < I; ++i) {
    for (int j = 0; j < J; ++j) {
      int sum = 0;
      for (int k = 0; k < K; ++k) {
        sum += A[idx2(i, k, K)] * B[idx2(k, j, J)];
      }
      C[idx2(i, j, J)] = sum;
    }
  }
}

void matmul_tiled_unrolled(const Matrix &A, const Matrix &B, Matrix &C, int I,
                           int J, int K) {
  constexpr int BI = 32;
  constexpr int BJ = 32;
  constexpr int BK = 64;

  std::fill(C.begin(), C.end(), 0);
  for (int ii = 0; ii < I; ii += BI) {
    const int i_end = std::min(ii + BI, I);
    for (int kk = 0; kk < K; kk += BK) {
      const int k_end = std::min(kk + BK, K);
      for (int jj = 0; jj < J; jj += BJ) {
        const int j_end = std::min(jj + BJ, J);
        for (int i = ii; i < i_end; ++i) {
          for (int k = kk; k < k_end; ++k) {
            const int a = A[idx2(i, k, K)];
            int j = jj;
            for (; j + 3 < j_end; j += 4) {
              C[idx2(i, j, J)] += a * B[idx2(k, j, J)];
              C[idx2(i, j + 1, J)] += a * B[idx2(k, j + 1, J)];
              C[idx2(i, j + 2, J)] += a * B[idx2(k, j + 2, J)];
              C[idx2(i, j + 3, J)] += a * B[idx2(k, j + 3, J)];
            }
            for (; j < j_end; ++j) {
              C[idx2(i, j, J)] += a * B[idx2(k, j, J)];
            }
          }
        }
      }
    }
  }
}

double benchmark_gemm(GemmFn fn, const Matrix &A, const Matrix &B, Matrix &C,
                      int I, int J, int K, int repeat) {
  const double start = now_seconds();
  for (int r = 0; r < repeat; ++r) {
    fn(A, B, C, I, J, K);
  }
  return (now_seconds() - start) / repeat;
}

int conv_output_size(const ConvParams &p) {
  return (p.height + 2 * p.padding - p.kernel) / p.stride + 1;
}

void fill_tensor(Matrix &m, int seed) {
  for (std::size_t i = 0; i < m.size(); ++i) {
    m[i] = static_cast<int>((i * 17 + seed * 23) % 5) - 2;
  }
}

void direct_convolution(const Matrix &input, const Matrix &weights,
                        Matrix &output, const ConvParams &p) {
  if (p.batch != 1) {
    throw std::runtime_error("Only batch=1 is supported in this lab");
  }

  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  const int kernel_area = p.kernel * p.kernel;
  std::fill(output.begin(), output.end(), 0);

  for (int oc = 0; oc < p.out_channels; ++oc) {
    for (int oh = 0; oh < out_h; ++oh) {
      for (int ow = 0; ow < out_w; ++ow) {
        int sum = 0;
        for (int ic = 0; ic < p.in_channels; ++ic) {
          for (int kh = 0; kh < p.kernel; ++kh) {
            for (int kw = 0; kw < p.kernel; ++kw) {
              const int ih = oh * p.stride + kh - p.padding;
              const int iw = ow * p.stride + kw - p.padding;
              if (ih < 0 || ih >= p.height || iw < 0 || iw >= p.width) {
                continue;
              }
              const int input_idx =
                  idx2(ic * p.height + ih, iw, p.width);
              const int weight_row = ic * kernel_area + kh * p.kernel + kw;
              sum += input[input_idx] *
                     weights[idx2(oc, weight_row, p.in_channels * kernel_area)];
            }
          }
        }
        output[idx2(oc, oh * out_w + ow, out_h * out_w)] = sum;
      }
    }
  }
}

void im2col(const Matrix &input, Matrix &columns, const ConvParams &p) {
  if (p.batch != 1) {
    throw std::runtime_error("Only batch=1 is supported in this lab");
  }

  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  const int kernel_area = p.kernel * p.kernel;
  const int cols = out_h * out_w;
  std::fill(columns.begin(), columns.end(), 0);

  for (int ic = 0; ic < p.in_channels; ++ic) {
    for (int kh = 0; kh < p.kernel; ++kh) {
      for (int kw = 0; kw < p.kernel; ++kw) {
        const int row = ic * kernel_area + kh * p.kernel + kw;
        for (int oh = 0; oh < out_h; ++oh) {
          for (int ow = 0; ow < out_w; ++ow) {
            const int ih = oh * p.stride + kh - p.padding;
            const int iw = ow * p.stride + kw - p.padding;
            const int col = oh * out_w + ow;
            if (ih >= 0 && ih < p.height && iw >= 0 && iw < p.width) {
              columns[idx2(row, col, cols)] =
                  input[idx2(ic * p.height + ih, iw, p.width)];
            }
          }
        }
      }
    }
  }
}

void im2col_convolution(const Matrix &input, const Matrix &weights,
                        Matrix &output, const ConvParams &p) {
  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  const int kernel_dim = p.in_channels * p.kernel * p.kernel;
  const int output_positions = out_h * out_w;
  Matrix columns(kernel_dim * output_positions);

  im2col(input, columns, p);
  matmul_ijk_write_cached(weights, columns, output, p.out_channels,
                          output_positions, kernel_dim);
}

double benchmark_conv(void (*fn)(const Matrix &, const Matrix &, Matrix &,
                                const ConvParams &),
                      const Matrix &input, const Matrix &weights,
                      Matrix &output, const ConvParams &p, int repeat) {
  const double start = now_seconds();
  for (int r = 0; r < repeat; ++r) {
    fn(input, weights, output, p);
  }
  return (now_seconds() - start) / repeat;
}

std::string conv_params_string(const ConvParams &p) {
  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  std::ostringstream oss;
  oss << "batch=" << p.batch << ";height=" << p.height
      << ";width=" << p.width << ";in_channels=" << p.in_channels
      << ";out_channels=" << p.out_channels << ";kernel=" << p.kernel
      << ";stride=" << p.stride << ";padding=" << p.padding
      << ";output=" << out_h << "x" << out_w;
  return oss.str();
}

void run_smoke() {
  const int I = 32;
  const int J = 40;
  const int K = 24;
  Matrix A(I * K), B(K * J), truth(I * J), C(I * J);
  fill_matrix(A, I, K, 1);
  fill_matrix(B, K, J, 2);
  matmul_ijk_write_cached(A, B, truth, I, J, K);

  const std::vector<GemmAlgorithm> gemm_tests = {
      {"matmul_ijk", matmul_ijk},
      {"matmul_ikj", matmul_ikj},
      {"matmul_AT", matmul_AT},
      {"matmul_BT", matmul_BT},
      {"matmul_ijk_write_cached", matmul_ijk_write_cached},
      {"matmul_tiled_unrolled", matmul_tiled_unrolled},
      {"matmul_BT_simd", matmul_BT_simd},
  };

  for (const auto &algo : gemm_tests) {
    algo.fn(A, B, C, I, J, K);
    check_equal(C, truth, algo.name);
  }
  std::cout << "Smoke GEMM correctness: passed\n";

  ConvParams p;
  p.height = 8;
  p.width = 8;
  p.in_channels = 3;
  p.out_channels = 4;
  p.kernel = 3;
  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  const int kernel_dim = p.in_channels * p.kernel * p.kernel;
  Matrix input(p.in_channels * p.height * p.width);
  Matrix weights(p.out_channels * kernel_dim);
  Matrix direct_out(p.out_channels * out_h * out_w);
  Matrix im2col_out(p.out_channels * out_h * out_w);
  fill_tensor(input, 3);
  fill_tensor(weights, 4);
  direct_convolution(input, weights, direct_out, p);
  im2col_convolution(input, weights, im2col_out, p);
  check_equal(im2col_out, direct_out, "im2col_convolution");
  std::cout << "Smoke convolution correctness: passed\n";
  std::cout << "All smoke tests passed\n";
}

void run_q1(int repeat) {
  const std::vector<int> dims = {256, 512, 1024};
  const std::vector<GemmAlgorithm> algorithms = {
      {"matmul_ijk", matmul_ijk},
      {"matmul_ikj", matmul_ikj},
      {"matmul_AT", matmul_AT},
      {"matmul_BT", matmul_BT},
  };

  std::cout << "Algorithm,I,J,K,avg_time\n";
  for (const int I : dims) {
    for (const int J : dims) {
      for (const int K : dims) {
        Matrix A(I * K), B(K * J), truth(I * J), C(I * J);
        fill_matrix(A, I, K, 1);
        fill_matrix(B, K, J, 2);
        matmul_ijk_write_cached(A, B, truth, I, J, K);

        for (const auto &algo : algorithms) {
          const double avg =
              benchmark_gemm(algo.fn, A, B, C, I, J, K, repeat);
          check_equal(C, truth, algo.name);
          std::cout << algo.name << "," << I << "," << J << "," << K << ","
                    << std::fixed << std::setprecision(6) << avg << "\n";
        }
      }
    }
  }
}

void run_q2(int repeat) {
  ConvParams p;
  const int out_h = conv_output_size(p);
  const int out_w = (p.width + 2 * p.padding - p.kernel) / p.stride + 1;
  const int kernel_dim = p.in_channels * p.kernel * p.kernel;
  Matrix input(p.in_channels * p.height * p.width);
  Matrix weights(p.out_channels * kernel_dim);
  Matrix direct_out(p.out_channels * out_h * out_w);
  Matrix im2col_out(p.out_channels * out_h * out_w);
  fill_tensor(input, 5);
  fill_tensor(weights, 6);

  const double direct_time =
      benchmark_conv(direct_convolution, input, weights, direct_out, p, repeat);
  const double im2col_time =
      benchmark_conv(im2col_convolution, input, weights, im2col_out, p, repeat);
  check_equal(im2col_out, direct_out, "im2col_convolution");

  const std::string params = conv_params_string(p);
  std::cout << "Method,params,avg_time,correct\n";
  std::cout << "direct_convolution,\"" << params << "\"," << std::fixed
            << std::setprecision(6) << direct_time << ",true\n";
  std::cout << "im2col_gemm,\"" << params << "\"," << std::fixed
            << std::setprecision(6) << im2col_time << ",true\n";
}

void run_q3(int I, int J, int K, int repeat) {
  const std::vector<GemmAlgorithm> algorithms = {
      {"matmul_ijk", matmul_ijk},
      {"matmul_ijk_write_cached", matmul_ijk_write_cached},
      {"matmul_tiled_unrolled", matmul_tiled_unrolled},
      {"matmul_BT_simd", matmul_BT_simd},
  };

  Matrix A(I * K), B(K * J), truth(I * J), C(I * J);
  fill_matrix(A, I, K, 7);
  fill_matrix(B, K, J, 8);
  matmul_ijk_write_cached(A, B, truth, I, J, K);

  std::cout << "Algorithm,I,J,K,avg_time,speedup_vs_ijk\n";
  double baseline_time = 0.0;
  for (const auto &algo : algorithms) {
    const double avg = benchmark_gemm(algo.fn, A, B, C, I, J, K, repeat);
    check_equal(C, truth, algo.name);
    if (std::string(algo.name) == "matmul_ijk") {
      baseline_time = avg;
    }
    const double speedup = baseline_time > 0.0 ? baseline_time / avg : 1.0;
    std::cout << algo.name << "," << I << "," << J << "," << K << ","
              << std::fixed << std::setprecision(6) << avg << ","
              << std::fixed << std::setprecision(3) << speedup << "\n";
  }
}

int parse_positive_int(const std::string &value, const std::string &option) {
  std::size_t parsed = 0;
  const int result = std::stoi(value, &parsed);
  if (parsed != value.size() || result <= 0) {
    throw std::runtime_error(option + " expects a positive integer");
  }
  return result;
}

Options parse_args(int argc, char **argv) {
  Options opts;
  for (int a = 1; a < argc; ++a) {
    const std::string arg = argv[a];
    if (arg == "--smoke") {
      opts.smoke = true;
    } else if (arg == "--q1") {
      opts.q1 = true;
    } else if (arg == "--q2") {
      opts.q2 = true;
    } else if (arg == "--q3") {
      opts.q3 = true;
    } else if (arg == "--repeat" || arg == "--i" || arg == "--j" ||
               arg == "--k") {
      if (a + 1 >= argc) {
        throw std::runtime_error(arg + " requires a value");
      }
      const int value = parse_positive_int(argv[++a], arg);
      if (arg == "--repeat") {
        opts.repeat = value;
      } else if (arg == "--i") {
        opts.i = value;
      } else if (arg == "--j") {
        opts.j = value;
      } else {
        opts.k = value;
      }
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: matmul [--smoke] [--q1] [--q2] [--q3]\n"
                << "              [--repeat N] [--i I] [--j J] [--k K]\n"
                << "\n"
                << "Default: --smoke\n";
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown argument: " + arg);
    }
  }

  if (!opts.smoke && !opts.q1 && !opts.q2 && !opts.q3) {
    opts.smoke = true;
  }
  return opts;
}

int main(int argc, char **argv) {
  try {
    const Options opts = parse_args(argc, argv);
    if (opts.smoke) {
      run_smoke();
    }
    if (opts.q1) {
      run_q1(opts.repeat);
    }
    if (opts.q2) {
      run_q2(opts.repeat);
    }
    if (opts.q3) {
      run_q3(opts.i, opts.j, opts.k, opts.repeat);
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
