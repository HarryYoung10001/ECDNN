#!/usr/bin/env bash
set -e

g++ matmul.cpp -o matmul -std=c++17 -O3 -Wall
./matmul "$@"
rm -f matmul matmul.exe
