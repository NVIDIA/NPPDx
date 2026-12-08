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

// Resize Example - NPPDx
// Demonstrates image resizing with various interpolation methods using the cow test image

#include <nppdx.hpp>

#include <iostream>
#include <vector>

#include "../common.hpp"
#include "../common/cpu_resize_reference.hpp"

// =============================================================================
// NPPDx Resize Kernel: Ingest -> Resize -> Exgest
// =============================================================================

template<typename Pipeline, unsigned int NumThreads>
__launch_bounds__(NumThreads) __global__
    void resize_kernel(const uint8_t* input, uint8_t* output, const unsigned int input_width,
                       const unsigned int input_height, const unsigned int output_width,
                       const unsigned int output_height) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto                                          arena = nppdx::make_pipeline_arena<Pipeline>(smem);

    // Step 1: Ingest input with halo
    nppdx::execute_pipeline_stage<0, Pipeline>(arena, input, input_width, input_height);

    // Step 2: Resize with intermediate tile
    nppdx::execute_pipeline_stage<1, Pipeline>(arena, input_width, input_height);

    // Step 3: Exgest resized output
    nppdx::execute_pipeline_stage<2, Pipeline>(arena, output, output_width, output_height);
}

// =============================================================================
// NPPDx Resize Execution - 2x Upscale with Cow Image
// =============================================================================
//
// Validation uses the shared CPU golden in ../common/cpu_resize_reference.hpp
// (nppdx::example::cpu_reference::resize<J, K, Method, Channels, T>).

template<int Arch, unsigned int NumChannels, unsigned int J, unsigned int K, nppdx::interpolation_method Method>
common::nppdx_results<uint8_t> run_nppdx_resize(uint8_t* d_input, uint8_t* d_output, const unsigned int input_width,
                                                const unsigned int input_height, const unsigned int output_width,
                                                const unsigned int output_height, const size_t output_size) {
    // Use tile size that divides 312x376 (cow image dimensions)
    constexpr unsigned int tile_x = 16;
    constexpr unsigned int tile_y = 16;


    // Ingest RGB24 with halo for resize
    using partial_ingest = decltype(nppdx::InputOutput<nppdx::input_output_direction::ingest>() +
                                    nppdx::InputFormat<nppdx::packing_format::rgb24>());

    // Resize operation
    using partial_resize = decltype(nppdx::Function<nppdx::function::resize>() + nppdx::Resize<J, K, Method>());

    using partial_exgest = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest>() +
                                    nppdx::OutputFormat<nppdx::packing_format::rgb24>());

    using args     = decltype(nppdx::SM<Arch>() + nppdx::TileSize<tile_x, tile_y>() + nppdx::BlockDim<256, 1, 1>());
    using pipeline = nppdx::pipeline_composer<args, partial_ingest, partial_resize, partial_exgest>;

    using ingest = nppdx::pipeline_execution_t<pipeline, 0>;
    using exgest = nppdx::pipeline_execution_t<pipeline, 2>;

    std::cout << "Input tile: " << ingest::tile_size_x << "x" << ingest::tile_size_y
              << " with halo=" << pipeline::input_halo.left_top.x << "x" << pipeline::input_halo.right_bottom.x << "x"
              << pipeline::input_halo.left_top.y << "x" << pipeline::input_halo.right_bottom.y << std::endl;
    std::cout << "Effective input tile: " << ingest::effective_tile_x << "x" << ingest::effective_tile_y << std::endl;
    std::cout << "Output tile: " << exgest::effective_tile_x << "x" << exgest::effective_tile_y << std::endl;
    std::cout << "Scale: " << J << ":" << K << " (" << (J > K ? "downscale" : "upscale") << ")" << std::endl;


    constexpr size_t       smem_size           = pipeline::shared_memory_size;
    constexpr dim3         suggested_block_dim = pipeline::suggested_block_dim;
    constexpr dim3         minimum_block_dim   = pipeline::minimum_block_dim;
    const dim3             grid_dim    = pipeline::calculate_launch_grid_dim(nppdx::uint2(input_width, input_height),
                                                                             nppdx::uint2(output_width, output_height));
    constexpr unsigned int num_threads = suggested_block_dim.x * suggested_block_dim.y * suggested_block_dim.z;

    std::cout << "Shared memory: " << smem_size << " bytes per block" << std::endl;
    std::cout << "Minimum block: " << minimum_block_dim.x << "x" << minimum_block_dim.y << "x" << minimum_block_dim.z
              << " | launch geometry: " << (pipeline::launch_uses_input_geometry ? "input" : "output") << std::endl;

    std::cout << "Grid: " << grid_dim.x << "x" << grid_dim.y << " | Suggested block: " << suggested_block_dim.x
              << std::endl;

    auto kernel_ptr = resize_kernel<pipeline, num_threads>;
    CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    std::cout << "\nRunning NPPDx resize ..." << std::endl;

    kernel_ptr<<<grid_dim, suggested_block_dim, smem_size>>>(d_input, d_output, input_width, input_height, output_width,
                                                             output_height);
    CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

    // Copy output to host
    std::vector<uint8_t> h_output(output_size);
    CUDA_CHECK_AND_EXIT(cudaMemcpy(h_output.data(), d_output, output_size, cudaMemcpyDeviceToHost));

    return common::nppdx_results<uint8_t> {h_output, 0.0f};
}

// =============================================================================
// Main Example Function
// =============================================================================

template<int Arch>
int resize_example() {
    std::cout << "=== NPPDx Resize Example (SM" << Arch << ") ===" << std::endl;

    // Cow image dimensions
    constexpr unsigned int input_width  = 312;
    constexpr unsigned int input_height = 376;
    constexpr unsigned int channels     = 3;

    constexpr unsigned int j      = 2; // Number of input samples
    constexpr unsigned int k      = 1; // Number of output samples
    constexpr auto         method = nppdx::interpolation_method::bilinear;

    constexpr unsigned int output_width  = input_width * k / j;
    constexpr unsigned int output_height = input_height * k / j;

    constexpr size_t input_size  = input_width * input_height * channels;
    constexpr size_t output_size = output_width * output_height * channels;

    std::cout << "Input: " << input_width << "x" << input_height << " RGB24 (" << input_size << " bytes)" << std::endl;
    std::cout << "Output: " << output_width << "x" << output_height << " RGB24 (" << output_size << " bytes)"
              << std::endl;

    // Load cow test image
    std::vector<uint8_t> h_input = common::load_or_generate_rgb_test_data(input_width, input_height);

    // Allocate device memory
    common::DevBuf d_input(input_size);
    common::DevBuf d_output(output_size);
    CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), input_size, cudaMemcpyHostToDevice));

    // Run NPPDx resize
    auto nppdx_result = run_nppdx_resize<Arch, channels, j, k, method>(
        d_input.d_buf, d_output.d_buf, input_width, input_height, output_width, output_height, output_size);

    // Generate CPU reference for comparison (shared golden; honors the `method` constexpr above).
    std::cout << "\nGenerating CPU reference (method " << static_cast<int>(method) << ")..." << std::endl;
    std::vector<uint8_t> cpu_reference =
        nppdx::example::cpu_reference::resize<j, k, method, channels, uint8_t>(
            h_input, static_cast<int>(input_width), static_cast<int>(input_height));

    // Compare NPPDx result against CPU reference
    std::cout << "\n--- Validation against CPU reference ---" << std::endl;
    auto error_stats = common::check_error_detailed(nppdx_result.output.data(), cpu_reference.data(), output_size,
                                                    3,    // tolerance per pixel
                                                    20,   // max errors to print
                                                    2.0,  // max avg error threshold
                                                    1, 1, // block size (ignored)
                                                    true, // print summary
                                                    false // don't print all errors
    );

    std::cout << "Max pixel difference: " << error_stats.max_abs_error << std::endl;
    std::cout << "Avg pixel difference: " << error_stats.avg_abs_error << std::endl;
    std::cout << "Pixels exceeding tolerance: " << error_stats.error_count << "/" << output_size << std::endl;

    // Write output files for visual inspection
    common::write_output_file("cow_resized_2x_nppdx.rgb", nppdx_result.output.data(), output_size);
    common::write_output_file("cow_resized_2x_cpu_ref.rgb", cpu_reference.data(), output_size);
    std::cout << "\nOutput dimensions: " << output_width << "x" << output_height << " (use raw RGB24 viewer)"
              << std::endl;

    bool passed = error_stats.passed;
    std::cout << "\nResult: " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed ? 0 : 1;
}

template<int Arch>
struct resize_example_functor {
    int operator()() const { return resize_example<Arch>(); }
};

int main() {
    return common::run_example_with_sm<resize_example_functor>();
}
