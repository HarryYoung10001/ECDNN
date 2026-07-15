# Repository Guidelines

## Project Structure & Module Organization
- `Lab2_2400012939/code/` contains the active C++17 lab sources. `strassen_impl.cpp` and `winograd_impl.cpp` hold the main implementations, `Makefile` builds the binaries, and `README.md` lists the required interfaces and constraints.
- `Lab2_2400012939/` also stores the submission PDFs (`Lab2-report.pdf`, `Lab2-slides.pdf`).
- `Lab1_GEMM_student/Lab1-GEMM-1/` is earlier GEMM material with `matmul.cpp`, helper scripts, and saved benchmark results. Treat it as reference unless a task explicitly targets Lab 1.

## Build, Test, and Development Commands
- `make -C Lab2_2400012939/code` builds both `strassen` and `winograd` with `g++ -std=c++17 -O3 -Wall`.
- `make -C Lab2_2400012939/code strassen` builds only the Strassen benchmark.
- `make -C Lab2_2400012939/code winograd` builds only the Winograd benchmark.
- `./strassen` prints runtime and max relative error for matrix multiplication.
- `./winograd` prints runtime and max error for convolution.
- `make -C Lab2_2400012939/code clean` removes generated binaries.

## Coding Style & Naming Conventions
- Match the existing C++ style in each file: 4-space indentation in Lab 2 sources, `snake_case` helper names such as `matrix_add` and `input_transform`, and uppercase transform constants such as `BT`, `G`, and `AT`.
- Keep changes warning-free under `g++ -std=c++17 -O3 -Wall`.
- No formatter or linter is configured, so follow the surrounding file style instead of introducing new conventions.

## Testing Guidelines
- There is no separate unit test suite.
- Use the built binaries as the correctness check. Each program compares against a reference implementation and prints a pass/fail line with the observed error.
- Keep the required function signatures unchanged; the templates in `README.md` are part of the contract.

## Commit & Pull Request Guidelines
- No usable Git history is present here, so there is no repo-specific commit convention to mirror. Use short imperative subjects, such as `Implement Winograd kernel transform`.
- For pull requests, include a brief summary, the commands you ran, and the benchmark/error output you observed.
- If you update submission artifacts, mention the affected PDFs or report files explicitly.

## Configuration Notes
- Do not add external numerical libraries. The lab templates expect standard-library-only C++.
