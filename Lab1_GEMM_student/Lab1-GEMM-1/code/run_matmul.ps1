$ErrorActionPreference = "Stop"

g++ .\matmul.cpp -o matmul -std=c++17 -O3 -Wall
.\matmul.exe @args
Remove-Item -LiteralPath .\matmul.exe -Force -ErrorAction SilentlyContinue
