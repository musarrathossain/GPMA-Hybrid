# GPMA-Hybrid

Hybrid CPU+GPU dynamic graph update system (prototype)

## Overview

This repository contains a prototype implementation of a hybrid CPU+GPU dynamic graph update system inspired by GPMA+/PMA designs. The implementation focuses on correctness and a clear architecture rather than maximum performance.

## Building

Requirements:
- CUDA toolkit
- CMake >= 3.18
- A compiler that supports C++14
- OpenMP

Build:
```bash
mkdir build
cd build
cmake ..
make -j
```

Run:
```bash
./gpma_hybrid
```

## Notes

- The current GPMA implementation uses an append+sort strategy as a functional prototype.
- A full lock-free PMA rebalancing implementation is non-trivial; the code is organized to make adding rebalancing kernels straightforward.
- The `bfs.cuh` file is a placeholder for BFS evaluation.

## License
MIT. See LICENSE.
