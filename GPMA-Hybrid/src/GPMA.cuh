#pragma once
#include "common.h"
#include <vector>
#include <type_traits>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/functional.h>

template <typename Device, typename T>
struct NativeVector;

template <typename T>
struct NativeVector<CPU, T> {
    using type = thrust::host_vector<T>;
};

template <typename T>
struct NativeVector<GPU, T> {
    using type = thrust::device_vector<T>;
};

template <typename Device>
class GPMA {
public:
    using VectorKey = typename NativeVector<Device, KEY_TYPE>::type;
    using VectorVal = typename NativeVector<Device, VALUE_TYPE>::type;
    using VectorSize = typename NativeVector<Device, SIZE_TYPE>::type;

    // Data
    VectorKey keys;
    VectorVal values;
    VectorSize row_offset; // For CSR compatibility

    SIZE_TYPE segment_length;
    SIZE_TYPE tree_height;
    SIZE_TYPE row_num;

    GPMA(SIZE_TYPE rows = 0) : row_num(rows), tree_height(1), segment_length(4) {
        // Initialize with small capacity
        keys.resize(4);
        values.resize(4);
        row_offset.resize(rows + 1, 0);
    }

    // Note: This is a functional prototype. It implements an append+sort model
    // rather than full PMA rebalancing. It is intentionally simple and
    // documented so you can extend it into a lock-free rebalance later.
    void update_batch(const std::vector<KEY_TYPE>& host_updates_keys,
                      const std::vector<VALUE_TYPE>& host_updates_vals) {

        // Append host updates into the container (copy to appropriate vector)
        size_t n = host_updates_keys.size();
        if (n == 0) return;

        if constexpr (std::is_same<Device, GPU>::value) {
            // Copy from host vectors into device vectors
            size_t old_size = keys.size();
            keys.resize(old_size + n);
            values.resize(old_size + n);
            // copy
            thrust::copy(host_updates_keys.begin(),
                         host_updates_keys.end(),
                         keys.begin() + old_size);
            thrust::copy(host_updates_vals.begin(),
                         host_updates_vals.end(),
                         values.begin() + old_size);

            // Sort by key on device
            thrust::sort_by_key(thrust::device,
                keys.begin(), keys.end(),
                values.begin());
        } else {
            // CPU host vectors
            size_t old_size = keys.size();
            keys.resize(old_size + n);
            values.resize(old_size + n);
            for (size_t i = 0; i < n; ++i) {
                keys[old_size + i] = host_updates_keys[i];
                values[old_size + i] = host_updates_vals[i];
            }
            // Sort by key on host
            thrust::sort_by_key(thrust::host,
                keys.begin(), keys.end(),
                values.begin());
        }

        // NOTE: Row offsets (CSR) reconstruction is application specific.
        // Here we provide a basic placeholder that can be extended for BFS.
        // The real PMA rebalancing algorithm is non-trivial and left as the
        // next step for performance optimization.
    }

    // Helper to get raw pointer for CUDA kernels (only valid for device vectors)
    KEY_TYPE* get_keys_ptr() {
        if constexpr (std::is_same<Device, GPU>::value) {
            return thrust::raw_pointer_cast(keys.data());
        } else {
            return keys.empty() ? nullptr : &keys[0];
        }
    }
};
