# Lab1 GEMM Experiment Data

Run date: 2026-07-14

## Commands

```powershell
g++ .\matmul.cpp -o matmul -std=c++17 -O3 -Wall
.\matmul.exe --q1 --repeat 32
.\matmul.exe --q2 --repeat 10
.\matmul.exe --q3 --i 512 --j 512 --k 512 --repeat 32
```

## Result Files

- Q1 raw data: `q1_results.csv`
- Q2 raw data: `q2_results.csv`
- Q3 raw data: `q3_results.csv`

## Q1 Aggregate Average Time

```csv
Algorithm,avg_time_over_27_shapes
matmul_ijk,0.461419
matmul_ikj,0.057528
matmul_AT,0.768315
matmul_BT,0.099791
```

## Q2 Results

```csv
Method,params,avg_time,correct
direct_convolution,"batch=1;height=56;width=56;in_channels=3;out_channels=64;kernel=3;stride=1;padding=0;output=54x54",0.001307,true
im2col_gemm,"batch=1;height=56;width=56;in_channels=3;out_channels=64;kernel=3;stride=1;padding=0;output=54x54",0.002129,true
```

## Q3 Results

```csv
Algorithm,I,J,K,avg_time,speedup_vs_ijk
matmul_ijk,512,512,512,0.111439,1.000
matmul_ijk_write_cached,512,512,512,0.115842,0.962
matmul_tiled_unrolled,512,512,512,0.045823,2.432
matmul_BT_simd,512,512,512,0.010815,10.304
```

## Notes

- Q1 produced 108 data rows: 27 matrix shapes times 4 algorithms.
- Q2 direct convolution and im2col GEMM both passed correctness checks.
- Q3 SIMD GEMM was the fastest tested optimization for 512x512x512.
