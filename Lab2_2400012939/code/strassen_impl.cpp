// CMSC5743 Lab 02 - Q1: Strassen Matrix Multiplication
// Completed Strassen implementation for the lab submission.
//
// Compile: g++ strassen_impl.cpp -o strassen -std=c++17 -O3 -Wall
// Run:     ./strassen
//
// Requirements:
//   - Implement Strassen algorithm for matrix multiplication C = A * B
//   - A is I x K, B is K x J (I, K, J in {256, 512, 1024})
//   - Compare runtime with naive matmul() from Lab 01
//   - Report speedup for each matrix size

#include <iostream>
#include <cstring>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <vector>
#include <sys/time.h>

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

// ============================================================
//  Helper: allocate / free n x n float matrix
// ============================================================
float** alloc_matrix(int n) {
    float** M = new float*[n];
    for (int i = 0; i < n; i++) {
        M[i] = new float[n]();
    }
    return M;
}

void free_matrix(float** M, int n) {
    for (int i = 0; i < n; i++) delete[] M[i];
    delete[] M;
}

#ifndef STRASSEN_THRESHOLD
#define STRASSEN_THRESHOLD 64
#endif

static constexpr int kStrassenThreshold = STRASSEN_THRESHOLD;

static inline int next_power_of_two(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

static void zero_block(float* M, int stride, int n) {
    for (int i = 0; i < n; ++i) {
        std::fill(M + i * stride, M + i * stride + n, 0.0f);
    }
}

static void add_block(const float* A, int strideA,
                      const float* B, int strideB,
                      float* C, int strideC, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * strideC + j] = A[i * strideA + j] + B[i * strideB + j];
        }
    }
}

static void sub_block(const float* A, int strideA,
                      const float* B, int strideB,
                      float* C, int strideC, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * strideC + j] = A[i * strideA + j] - B[i * strideB + j];
        }
    }
}

static void add_inplace_block(float* C, int strideC,
                              const float* A, int strideA, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * strideC + j] += A[i * strideA + j];
        }
    }
}

static void sub_inplace_block(float* C, int strideC,
                              const float* A, int strideA, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * strideC + j] -= A[i * strideA + j];
        }
    }
}

static void matmul_naive_block(const float* A, int strideA,
                               const float* B, int strideB,
                               float* C, int strideC, int n) {
    for (int i = 0; i < n; ++i) {
        float* crow = C + i * strideC;
        std::fill(crow, crow + n, 0.0f);
        const float* arow = A + i * strideA;
        for (int k = 0; k < n; ++k) {
            const float a = arow[k];
            const float* brow = B + k * strideB;
            for (int j = 0; j < n; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

static void strassen_block(const float* A, int strideA,
                           const float* B, int strideB,
                           float* C, int strideC, int n) {
    if (n <= kStrassenThreshold) {
        matmul_naive_block(A, strideA, B, strideB, C, strideC, n);
        return;
    }

    const int h = n / 2;
    const float* A11 = A;
    const float* A12 = A + h;
    const float* A21 = A + h * strideA;
    const float* A22 = A + h * strideA + h;
    const float* B11 = B;
    const float* B12 = B + h;
    const float* B21 = B + h * strideB;
    const float* B22 = B + h * strideB + h;

    float* C11 = C;
    float* C12 = C + h;
    float* C21 = C + h * strideC;
    float* C22 = C + h * strideC + h;

    zero_block(C, strideC, n);

    std::vector<float> T1(h * h);
    std::vector<float> T2(h * h);
    std::vector<float> M(h * h);

    // M1 = (A11 + A22)(B11 + B22)
    add_block(A11, strideA, A22, strideA, T1.data(), h, h);
    add_block(B11, strideB, B22, strideB, T2.data(), h, h);
    strassen_block(T1.data(), h, T2.data(), h, M.data(), h, h);
    add_inplace_block(C11, strideC, M.data(), h, h);
    add_inplace_block(C22, strideC, M.data(), h, h);

    // M2 = (A21 + A22)B11
    add_block(A21, strideA, A22, strideA, T1.data(), h, h);
    strassen_block(T1.data(), h, B11, strideB, M.data(), h, h);
    add_inplace_block(C21, strideC, M.data(), h, h);
    sub_inplace_block(C22, strideC, M.data(), h, h);

    // M3 = A11(B12 - B22)
    sub_block(B12, strideB, B22, strideB, T2.data(), h, h);
    strassen_block(A11, strideA, T2.data(), h, M.data(), h, h);
    add_inplace_block(C12, strideC, M.data(), h, h);
    add_inplace_block(C22, strideC, M.data(), h, h);

    // M4 = A22(B21 - B11)
    sub_block(B21, strideB, B11, strideB, T2.data(), h, h);
    strassen_block(A22, strideA, T2.data(), h, M.data(), h, h);
    add_inplace_block(C11, strideC, M.data(), h, h);
    add_inplace_block(C21, strideC, M.data(), h, h);

    // M5 = (A11 + A12)B22
    add_block(A11, strideA, A12, strideA, T1.data(), h, h);
    strassen_block(T1.data(), h, B22, strideB, M.data(), h, h);
    sub_inplace_block(C11, strideC, M.data(), h, h);
    add_inplace_block(C12, strideC, M.data(), h, h);

    // M6 = (A21 - A11)(B11 + B12)
    sub_block(A21, strideA, A11, strideA, T1.data(), h, h);
    add_block(B11, strideB, B12, strideB, T2.data(), h, h);
    strassen_block(T1.data(), h, T2.data(), h, M.data(), h, h);
    add_inplace_block(C22, strideC, M.data(), h, h);

    // M7 = (A12 - A22)(B21 + B22)
    sub_block(A12, strideA, A22, strideA, T1.data(), h, h);
    add_block(B21, strideB, B22, strideB, T2.data(), h, h);
    strassen_block(T1.data(), h, T2.data(), h, M.data(), h, h);
    add_inplace_block(C11, strideC, M.data(), h, h);
}

// ============================================================
//  Matrix addition  C = A + B  (n x n)
// ============================================================
void matrix_add(float** A, float** B, float** C, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i][j] = A[i][j] + B[i][j];
        }
    }
}

// ============================================================
//  Matrix subtraction  C = A - B  (n x n)
// ============================================================
void matrix_sub(float** A, float** B, float** C, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i][j] = A[i][j] - B[i][j];
        }
    }
}

// ============================================================
//  Strassen algorithm for n x n square matrices
//        C = A * B
//        n is guaranteed to be a power of 2.
//        Base case: when n <= threshold, fall back to naive multiply.
// ============================================================
void strassen(float** A, float** B, float** C, int n) {
    std::vector<float> A_buf(n * n);
    std::vector<float> B_buf(n * n);
    std::vector<float> C_buf(n * n);

    for (int i = 0; i < n; i++) {
        std::memcpy(A_buf.data() + i * n, A[i], sizeof(float) * n);
        std::memcpy(B_buf.data() + i * n, B[i], sizeof(float) * n);
    }

    strassen_block(A_buf.data(), n, B_buf.data(), n, C_buf.data(), n, n);

    for (int i = 0; i < n; i++) {
        std::memcpy(C[i], C_buf.data() + i * n, sizeof(float) * n);
    }
}

// ============================================================
//  Top-level Strassen multiply for non-square matrices
//        C (I x J) = A (I x K) * B (K x J)
//        Must handle non-power-of-2 dimensions by padding.
// ============================================================
void strassen_multiply(const float* A, int I, int K,
                       const float* B, int K2, int J,
                       float* C) {
    assert(K == K2);

    const int N = next_power_of_two(std::max(I, std::max(K, J)));

    std::vector<float> A_pad(N * N, 0.0f);
    std::vector<float> B_pad(N * N, 0.0f);
    std::vector<float> C_pad(N * N, 0.0f);

    for (int i = 0; i < I; i++) {
        std::memcpy(A_pad.data() + i * N, A + i * K, sizeof(float) * K);
    }
    for (int i = 0; i < K; i++) {
        std::memcpy(B_pad.data() + i * N, B + i * J, sizeof(float) * J);
    }

    strassen_block(A_pad.data(), N, B_pad.data(), N, C_pad.data(), N, N);

    for (int i = 0; i < I; i++) {
        std::memcpy(C + i * J, C_pad.data() + i * N, sizeof(float) * J);
    }
}

// ============================================================
//  Naive matmul for correctness verification
//  C (I x J) = A (I x K) * B (K x J)
//  A, B, C are stored in row-major order.
// ============================================================
void matmul_naive(const float* A, int I, int K,
                  const float* B, int K2, int J,
                  float* C) {
    assert(K == K2);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * J + j];
            }
            C[i * J + j] = sum;
        }
    }
}

// ============================================================
//  Verify Strassen result against naive matmul
// ============================================================
void verify(const float* C_strassen, const float* C_naive, int I, int J) {
    float max_rel_err = 0.0f;
    for (int i = 0; i < I * J; i++) {
        float err = std::fabs(C_strassen[i] - C_naive[i]);
        float denom = std::max(std::fabs(C_naive[i]), 1.0f);
        float rel = err / denom;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    std::cout << "  Max relative error: " << max_rel_err;
    if (max_rel_err < 1e-3f)
        std::cout << "  [PASS]" << std::endl;
    else
        std::cout << "  [FAIL]" << std::endl;
}

// ============================================================
//  Benchmark
// ============================================================
int main() {
    const int sizes[] = {256, 512, 1024};
    const int num_runs = 5;

    srand(42);

    for (int s = 0; s < 3; s++) {
        int n = sizes[s];
        int I = n, K = n, J = n;

        float* A = new float[I * K];
        float* B = new float[K * J];
        float* C_naive = new float[I * J];
        float* C_strassen = new float[I * J];

        for (int i = 0; i < I * K; i++) A[i] = (float)(rand() % 100) / 10.0f;
        for (int i = 0; i < K * J; i++) B[i] = (float)(rand() % 100) / 10.0f;

        // Benchmark naive
        double t_naive = 0;
        for (int r = 0; r < num_runs; r++) {
            double t = get_time();
            matmul_naive(A, I, K, B, K, J, C_naive);
            t_naive += get_time() - t;
        }
        t_naive /= num_runs;

        // Benchmark Strassen
        double t_strassen = 0;
        for (int r = 0; r < num_runs; r++) {
            double t = get_time();
            strassen_multiply(A, I, K, B, K, J, C_strassen);
            t_strassen += get_time() - t;
        }
        t_strassen /= num_runs;

        std::cout << "Matrix size: " << n << " x " << n << std::endl;
        std::cout << "  Naive:    " << t_naive    << " s" << std::endl;
        std::cout << "  Strassen: " << t_strassen << " s" << std::endl;
        std::cout << "  Speedup:  " << t_naive / t_strassen << "x" << std::endl;
        verify(C_strassen, C_naive, I, J);
        std::cout << std::endl;

        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_strassen;
    }

    return 0;
}
