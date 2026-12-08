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

// execute_pipeline Example - one helper runs the full linear pipeline
//
// Pipeline:
//   ingest -> box_blur -> resize(2:1) -> exgest

#include <nppdx.hpp>

#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "../common.hpp"

namespace {

    constexpr unsigned int kInputWidth   = 312;
    constexpr unsigned int kInputHeight  = 376;
    constexpr unsigned int kOutputWidth  = 156;
    constexpr unsigned int kOutputHeight = 188;
    constexpr unsigned int kTileX        = 16;
    constexpr unsigned int kTileY        = 16;

    constexpr std::size_t rgb24_bytes(unsigned int width, unsigned int height) {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    }

    template<typename Pipeline, unsigned int NumThreads>
    __launch_bounds__(NumThreads) __global__
        void execute_pipeline_kernel(const std::uint8_t* input, std::uint8_t* output, unsigned int input_width,
                                     unsigned int input_height, unsigned int output_width, unsigned int output_height) {
        extern __shared__ __align__(16) unsigned char smem[];
        auto                                          arena = nppdx::make_pipeline_arena<Pipeline>(smem);

        nppdx::execute_pipeline<Pipeline>(arena, input, output, nppdx::int2 {int(input_width), int(input_height)},
                                          nppdx::int2 {int(output_width), int(output_height)});
    }

    template<int Arch>
    int execute_pipeline_example() {
        using namespace nppdx;

        using args = decltype(SM<Arch>() + TileSize<kTileX, kTileY>() + BlockDim<256, 1, 1>());

        using ingest_partial =
            decltype(InputOutput<input_output_direction::ingest>() + InputFormat<packing_format::rgb24>());
        using blur_partial   = decltype(Function<function::box_blur>() + BoxBlur<3, 3>());
        using resize_partial = decltype(Function<function::resize>() + Resize<2, 1, interpolation_method::bilinear>());
        using exgest_partial =
            decltype(InputOutput<input_output_direction::exgest>() + OutputFormat<packing_format::rgb24>());

        using pipeline = pipeline_composer<args, ingest_partial, blur_partial, resize_partial, exgest_partial>;

        constexpr size_t       smem_size   = pipeline::shared_memory_size;
        constexpr dim3         block_dim   = pipeline::suggested_block_dim;
        constexpr unsigned int num_threads = block_dim.x * block_dim.y * block_dim.z;
        const dim3             grid_dim = pipeline::calculate_launch_grid_dim(nppdx::uint2(kInputWidth, kInputHeight),
                                                                              nppdx::uint2(kOutputWidth, kOutputHeight));


        auto h_input = common::load_or_generate_rgb_test_data(kInputWidth, kInputHeight);

        common::DevBuf d_input(rgb24_bytes(kInputWidth, kInputHeight));
        common::DevBuf d_output(rgb24_bytes(kOutputWidth, kOutputHeight));
        CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), h_input.size(), cudaMemcpyHostToDevice));

        std::cout << "=== execute_pipeline Example (SM" << Arch << ") ===\n";
        std::cout << "Pipeline: ingest -> box_blur -> resize(2:1) -> exgest\n";
        std::cout << "Input: " << kInputWidth << "x" << kInputHeight << " RGB24\n";
        std::cout << "Output: " << kOutputWidth << "x" << kOutputHeight << " RGB24\n";
        std::cout << "Shared memory: " << smem_size << " bytes\n";
        std::cout << "Grid: " << grid_dim.x << "x" << grid_dim.y << " | Block: " << block_dim.x << "x" << block_dim.y
                  << "x" << block_dim.z << '\n';
        std::cout << "Kernel body uses one call: nppdx::execute_pipeline<Pipeline>(..., input_size, output_size)\n";

        auto kernel_ptr = execute_pipeline_kernel<pipeline, num_threads>;
        CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

        kernel_ptr<<<grid_dim, block_dim, smem_size>>>(d_input.d_buf, d_output.d_buf, kInputWidth, kInputHeight,
                                                       kOutputWidth, kOutputHeight);
        CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

        std::vector<std::uint8_t> h_output(rgb24_bytes(kOutputWidth, kOutputHeight));
        CUDA_CHECK_AND_EXIT(cudaMemcpy(h_output.data(), d_output.d_buf, h_output.size(), cudaMemcpyDeviceToHost));

        common::write_output_file("cow_execute_pipeline_blur_resize.rgb", h_output.data(), h_output.size());
        std::cout << "Visual inspection: cow_execute_pipeline_blur_resize.rgb at " << kOutputWidth << "x"
                  << kOutputHeight << '\n';

        return 0;
    }

    template<int Arch>
    struct execute_pipeline_example_functor {
        int operator()() const { return execute_pipeline_example<Arch>(); }
    };

} // namespace

int main() {
    return common::run_example_with_sm<execute_pipeline_example_functor>();
}
