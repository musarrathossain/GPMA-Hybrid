#pragma once
#include "GPMA.cuh"
#include <array>
#include <vector>
#include <omp.h>

template <size_t CPU_INSTANCES, size_t GPU_INSTANCES>
class GPMA_multidev {
private:
    static constexpr size_t TOTAL_INSTANCES = CPU_INSTANCES + GPU_INSTANCES;

    std::array<GPMA<CPU>*, CPU_INSTANCES> ptrs_cpu;
    std::array<GPMA<GPU>*, GPU_INSTANCES> ptrs_gpu;

public:
    GPMA_multidev(SIZE_TYPE total_rows) {
        for (size_t i = 0; i < CPU_INSTANCES; ++i) {
            ptrs_cpu[i] = new GPMA<CPU>(total_rows);
        }
        for (size_t i = 0; i < GPU_INSTANCES; ++i) {
            ptrs_gpu[i] = new GPMA<GPU>(total_rows);
        }
    }

    ~GPMA_multidev() {
        for (size_t i = 0; i < CPU_INSTANCES; ++i) delete ptrs_cpu[i];
        for (size_t i = 0; i < GPU_INSTANCES; ++i) delete ptrs_gpu[i];
    }

    // Map a key to a device index (0..TOTAL_INSTANCES-1)
    size_t select_device(KEY_TYPE key) {
        size_t hash = static_cast<size_t>(key) % (CPU_INSTANCES + (GPU_INSTANCES * GPU_FACTOR));
        if (hash < CPU_INSTANCES) return hash;
        // Map the remaining hashes to GPU instances round-robin
        size_t gpu_area = hash - CPU_INSTANCES;
        size_t gpu_index = gpu_area % GPU_INSTANCES;
        return CPU_INSTANCES + gpu_index;
    }

    // Multi-device Update
    void update_batch(const std::vector<KEY_TYPE>& keys, const std::vector<VALUE_TYPE>& vals) {
        size_t m = keys.size();
        if (m == 0) return;

        std::vector<std::vector<KEY_TYPE>> batches_keys(TOTAL_INSTANCES);
        std::vector<std::vector<VALUE_TYPE>> batches_vals(TOTAL_INSTANCES);

        // Dispatch to instances
        for (size_t i = 0; i < m; ++i) {
            size_t dev_id = select_device(keys[i]);
            batches_keys[dev_id].push_back(keys[i]);
            batches_vals[dev_id].push_back(vals[i]);
        }

        // Parallel execution: CPU section and GPU section
        #pragma omp parallel sections
        {
            #pragma omp section
            {
                for (size_t i = 0; i < CPU_INSTANCES; ++i) {
                    if (!batches_keys[i].empty())
                        ptrs_cpu[i]->update_batch(batches_keys[i], batches_vals[i]);
                }
            }

            #pragma omp section
            {
                for (size_t gi = 0; gi < GPU_INSTANCES; ++gi) {
                    size_t idx = CPU_INSTANCES + gi;
                    if (!batches_keys[idx].empty())
                        ptrs_gpu[gi]->update_batch(batches_keys[idx], batches_vals[idx]);
                }
            }
        }
    }
};
