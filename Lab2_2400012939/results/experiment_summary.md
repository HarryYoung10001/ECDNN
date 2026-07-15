# Lab2 Experiment Summary

Run date: 2026-07-15

## Commands

```bash
make -C Lab2_2400012939/code
cd Lab2_2400012939/code && ./strassen
cd Lab2_2400012939/code && ./winograd
cd Lab1_GEMM_student/Lab1-GEMM-1/code && bash run_matmul.sh --q2 --repeat 10
g++ -std=c++17 -O3 -Wall -DSTRASSEN_THRESHOLD=32 Lab2_2400012939/code/strassen_impl.cpp -o /tmp/strassen32
g++ -std=c++17 -O3 -Wall -DSTRASSEN_THRESHOLD=128 Lab2_2400012939/code/strassen_impl.cpp -o /tmp/strassen128
/tmp/strassen32
/tmp/strassen128
/tmp/test_strassen
/tmp/test_winograd
```

## Build Result

`make -C Lab2_2400012939/code` completed successfully with `g++ -std=c++17 -O3 -Wall` for both binaries.

## Q1 Strassen Results

Default threshold: `STRASSEN_THRESHOLD=64`.

| Matrix size | Naive (s) | Strassen (s) | Speedup | Max relative error | Status |
|---:|---:|---:|---:|---:|:---:|
| 256 x 256 | 0.018359 | 0.00232701 | 7.88953x | 2.75139e-06 | PASS |
| 512 x 512 | 0.153847 | 0.0201774 | 7.62473x | 5.62508e-06 | PASS |
| 1024 x 1024 | 4.89288 | 0.0959222 | 51.0088x | 1.31208e-05 | PASS |

## Q2 Winograd Results

| Direct (s) | Winograd (s) | Speedup vs direct | Max error | Status |
|---:|---:|---:|---:|:---:|
| 0.000293398 | 0.000631213 | 0.464816x | 6.10352e-05 | PASS |

## Lab1 Q2 Baseline

| Method | Avg time (s) | Correct |
|---|---:|:---:|
| direct_convolution | 0.010135 | true |
| im2col_gemm | 0.003424 | true |

## Strassen Threshold Sweep

All tested thresholds passed correctness. Threshold `64` is retained because it gives the best overall Strassen runtime among the tested defaults.

| Threshold | Size | Naive (s) | Strassen (s) | Speedup | Max relative error | Status |
|---:|---:|---:|---:|---:|---:|:---:|
| 32 | 256 | 0.0170362 | 0.00220332 | 7.73208x | 4.16562e-06 | PASS |
| 32 | 512 | 0.124543 | 0.0186436 | 6.68021x | 8.77921e-06 | PASS |
| 32 | 1024 | 4.1202 | 0.117367 | 35.1052x | 2.21272e-05 | PASS |
| 64 | 256 | 0.018359 | 0.00232701 | 7.88953x | 2.75139e-06 | PASS |
| 64 | 512 | 0.153847 | 0.0201774 | 7.62473x | 5.62508e-06 | PASS |
| 64 | 1024 | 4.89288 | 0.0959222 | 51.0088x | 1.31208e-05 | PASS |
| 128 | 256 | 0.0180356 | 0.00355339 | 5.0756x | 1.99054e-06 | PASS |
| 128 | 512 | 0.120813 | 0.0252148 | 4.79136x | 4.19149e-06 | PASS |
| 128 | 1024 | 4.05068 | 0.177511 | 22.8193x | 8.55286e-06 | PASS |

## Extra Validation

| Test | Error | Status |
|---|---:|:---:|
| Strassen `3x5 * 5x4` | max_rel = 0 | PASS |
| Strassen `17x31 * 31x9` | max_rel = 0 | PASS |
| Winograd `C_in=1, C_out=1, H=4, W=4` | max_err = 2.38419e-07 | PASS |
| Winograd `C_in=2, C_out=2, H=5, W=5` | max_err = 4.76837e-07 | PASS |
