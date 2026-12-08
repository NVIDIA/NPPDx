/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef DEVICE_MANAGEMENT_HPP
#define DEVICE_MANAGEMENT_HPP

#ifdef NPPDX_CLANG_CUDA_COMPAT

#    include "cuda_compat/device_management.hpp"

#else

#    include <cstddef>
#    include <cstdint>

#    include <cuda_runtime.h>

#    include <nppdx/pipeline.hpp>
#    include <nppdx/utils.hpp>

#    include "error_checking.hpp"
#    include "macros.hpp"

namespace common {
    inline unsigned int get_cuda_device_arch() {
        int device;
        CUDA_CHECK_AND_EXIT(cudaGetDevice(&device));

        int major = 0;
        int minor = 0;
        CUDA_CHECK_AND_EXIT(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CUDA_CHECK_AND_EXIT(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));

        return static_cast<unsigned int>(major) * 100 + static_cast<unsigned int>(minor) * 10;
    }

    namespace cuda_runtime {
        struct DevBuf {
            uint8_t* d_buf;

            // Prevent double-free by making non-copyable and non-movable.
            // For more complex workflows, the move constructor/assignment operator should be defined.
            DevBuf(const DevBuf&)            = delete;
            DevBuf& operator=(const DevBuf&) = delete;
            DevBuf(DevBuf&&)                 = delete;
            DevBuf& operator=(DevBuf&&)      = delete;

            DevBuf(std::size_t size): d_buf(nullptr) { CUDA_CHECK_AND_EXIT(cudaMalloc(&d_buf, size)); }

            ~DevBuf() { CUDA_CHECK_AND_EXIT(cudaFree(d_buf)); }
        };

        struct CudaStream {
            cudaStream_t stream;

            // Prevent double-free by making non-copyable and non-movable.
            // For more complex workflows, the move constructor/assignment operator should be defined.
            CudaStream(const CudaStream&)            = delete;
            CudaStream& operator=(const CudaStream&) = delete;
            CudaStream(CudaStream&&)                 = delete;
            CudaStream& operator=(CudaStream&&)      = delete;

            CudaStream() { CUDA_CHECK_AND_EXIT(cudaStreamCreate(&stream)); }

            ~CudaStream() { CUDA_CHECK_AND_EXIT(cudaStreamDestroy(stream)); }

            operator cudaStream_t() const { return stream; }
        };
    } // namespace cuda_runtime

    using DevBuf     = cuda_runtime::DevBuf;
    using CudaStream = cuda_runtime::CudaStream;

    template<class Pipeline, class InputArg, class OutputArg>
    __launch_bounds__(nppdx::dim3_product(Pipeline::suggested_block_dim)) __global__
        void execute_pipeline_kernel(InputArg input, OutputArg output, nppdx::int2 input_size,
                                     nppdx::int2 output_size) {
        extern __shared__ __align__(16) unsigned char smem[];
        auto                                          arena = nppdx::make_pipeline_arena<Pipeline>(smem);
        nppdx::execute_pipeline<Pipeline>(arena, input, output, input_size, output_size);
    }

    template<class Pipeline, class InputArg, class OutputArg>
    NPPDX_DECL_H void launch_pipeline(const InputArg& input, const OutputArg& output, nppdx::int2 input_size,
                                      nppdx::int2 output_size, cudaStream_t stream = nullptr) {
        constexpr dim3 block_dim = Pipeline::suggested_block_dim;
        const dim3 grid_dim = Pipeline::calculate_launch_grid_dim(nppdx::uint2(input_size), nppdx::uint2(output_size));
        constexpr int total_smem = Pipeline::shared_memory_size;

        auto kernel_ptr = execute_pipeline_kernel<Pipeline, InputArg, OutputArg>;
        CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, total_smem));

        kernel_ptr<<<grid_dim, block_dim, total_smem, stream>>>(input, output, input_size, output_size);
    }
} // namespace common

#endif

#endif // DEVICE_MANAGEMENT_HPP
