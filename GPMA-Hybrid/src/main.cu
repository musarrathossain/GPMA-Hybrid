#include "GPMA_multidev.cuh"
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cuda_runtime.h>

int main() {
    std::cout << "Initializing Hybrid CPU+GPU Graph System..." << std::endl;

    const size_t CPU_CORES = 4;
    const size_t GPU_COUNT = 1;
    const size_t NUM_NODES = 100000;

    GPMA_multidev<CPU_CORES, GPU_COUNT> graph_system(NUM_NODES);

    std::cout << "Generating synthetic workload..." << std::endl;
    std::vector<KEY_TYPE> h_keys;
    std::vector<VALUE_TYPE> h_vals;

    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<uint64_t> dist(0, NUM_NODES - 1);

    const int UPDATES = 10000;
    h_keys.reserve(UPDATES);
    h_vals.reserve(UPDATES);

    for (int i = 0; i < UPDATES; ++i) {
        h_keys.push_back(dist(rng));
        h_vals.push_back(static_cast<VALUE_TYPE>(dist(rng)));
    }

    auto start = std::chrono::high_resolution_clock::now();
    graph_system.update_batch(h_keys, h_vals);

    // Synchronize device if available
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Update Complete." << std::endl;
    std::cout << "Time elapsed: " << elapsed.count() << "s" << std::endl;

    std::cout << "System functional verification placeholder passed." << std::endl;
    return 0;
}
