/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


#include <nppdx.hpp>

#include <iostream>
#include <tuple>
#include <vector>
#include <string>
#include <fstream>

#include "../common.hpp"

#include <type_traits>

namespace {

    // Kernels

    template<typename Pipeline>
    __global__ void rgb24_ingest_exgest_simple_gamma_kernel(const uint8_t* rgb_input,  // RGB24 input
                                                            uint8_t*       rgb_output, // RGB24 output
                                                            int width, int height) {
        extern __shared__ __align__(16) unsigned char smem[];
        auto                                          arena = nppdx::make_pipeline_arena<Pipeline>(smem);

        static_assert(Pipeline::op_count == 3 || Pipeline::op_count == 4,
                      "rgb_gamma_example expects ingest + gamma [+ gamma] + exgest pipelines");

        nppdx::execute_pipeline_stage<0, Pipeline>(arena, rgb_input, width, height);
        nppdx::execute_pipeline_stage<1, Pipeline>(arena, width, height);

        if constexpr (Pipeline::op_count == 4) {
            nppdx::execute_pipeline_stage<2, Pipeline>(arena, width, height);
        }

        nppdx::execute_pipeline_stage<Pipeline::op_count - 1, Pipeline>(arena, rgb_output, width, height);
    }


    // Image dimensions (matching cow image size for consistency)
    constexpr int width    = 312;
    constexpr int height   = 376;
    constexpr int rgb_size = width * height * 3;

    static void write_image_to_rgb_file(const std::string& file_name, const std::vector<uint8_t>& h_image_data,
                                        const std::string& image_type) {
        std::ofstream rgb_file(file_name, std::ios::binary);
        if (rgb_file) {
            rgb_file.write(reinterpret_cast<const char*>(h_image_data.data()), rgb_size);
            std::cout << image_type << " image is written to the file: " << file_name << std::endl;
        } else {
            std::cout << "Unable to write " << image_type << " image to a file" << std::endl;
        }
    }

    static auto check_output_error(const std::vector<uint8_t>& h_rgb24_input,
                                   uint8_t* d_output) -> std::tuple<std::vector<uint8_t>, std::vector<uint8_t>> {
        std::vector<uint8_t> h_output_image(rgb_size), difference_image(rgb_size);

        // Get image data from device
        CUDA_CHECK_AND_EXIT(cudaMemcpy(h_output_image.data(), d_output, rgb_size, cudaMemcpyDeviceToHost));

        // Build difference image for visualization
        for (int i = 0; i < rgb_size; ++i) {
            difference_image[i] = static_cast<uint8_t>(
                std::abs(static_cast<int>(h_rgb24_input[i]) - static_cast<int>(h_output_image[i])));
        }

        // Compute and print error statistics
        common::compute_conversion_stats(h_rgb24_input.data(), h_output_image.data(), rgb_size,
                                         /*error_threshold=*/0, /*max_error_limit=*/40, /*avg_error_limit=*/3.0,
                                         /*print=*/true, /*test_name=*/"Gamma roundtrip");

        return {h_output_image, difference_image};
    }

    using transfer_fun = nppdx::gamma_transfer_function;
    using nppdx::gamma_dir;

    template<int Arch>
    struct ExampleContext {
        static constexpr unsigned int tile_x = 32;
        static constexpr unsigned int tile_y = 16;

        using args = decltype(nppdx::SM<Arch>() + nppdx::TileSize<tile_x, tile_y>());

        using RGBIngestPartial = decltype(nppdx::InputOutput<nppdx::input_output_direction::ingest>() +
                                          nppdx::InputFormat<nppdx::packing_format::rgb24>());

        using RGBExgestPartial = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest>() +
                                          nppdx::OutputFormat<nppdx::packing_format::rgb24>());

        template<nppdx::gamma_dir Dir, transfer_fun TransferFun>
        using GammaPartial = decltype(nppdx::Function<nppdx::function::gamma>() +
                                      nppdx::GammaTransform<nppdx::bit_depth::bpp_8u, Dir, TransferFun>());

        int rgb_gamma_example();

        int operator()() { return rgb_gamma_example(); }

    private:
        template<typename FirstGammaOp, typename SecondGammaOp = void>
        void do_gamma_test(std::string const& prefix, const std::vector<uint8_t>& h_rgb24_input) {
            constexpr bool is_verification = !std::is_same_v<SecondGammaOp, void>;

            // Allocate buffers and populate input buffer with RGB values from the image
            common::DevBuf d_input(rgb_size);
            common::DevBuf d_output(rgb_size);

            CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_rgb24_input.data(), rgb_size, cudaMemcpyHostToDevice));

            using pipeline = std::conditional_t<
                std::is_same_v<SecondGammaOp, void>,
                nppdx::pipeline_composer<args, RGBIngestPartial, FirstGammaOp, RGBExgestPartial>,
                nppdx::pipeline_composer<args, RGBIngestPartial, FirstGammaOp, SecondGammaOp, RGBExgestPartial>>;

            constexpr dim3     block_dim = pipeline::suggested_block_dim;
            const nppdx::uint2 image_size(width, height);
            const dim3         grid_dim  = pipeline::calculate_launch_grid_dim(image_size, image_size);
            constexpr size_t   smem_size = pipeline::shared_memory_size;

            rgb24_ingest_exgest_simple_gamma_kernel<pipeline>
                <<<grid_dim, block_dim, smem_size>>>(d_input.d_buf, d_output.d_buf, width, height);

            CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

            std::vector<uint8_t> h_output_image;

            // Check and output results
            if constexpr (is_verification) {
                std::vector<uint8_t> difference_image;
                std::tie(h_output_image, difference_image) = check_output_error(h_rgb24_input, d_output.d_buf);
                write_image_to_rgb_file(prefix + "_diff.rgb", difference_image, "Difference");
            } else {
                // Copy results to host
                h_output_image = std::vector<uint8_t>(rgb_size);
                CUDA_CHECK_AND_EXIT(
                    cudaMemcpy(h_output_image.data(), d_output.d_buf, rgb_size, cudaMemcpyDeviceToHost));
            }

            write_image_to_rgb_file(prefix + "_result.rgb", h_output_image, "Output");
        }
    };

    // Actual Example function

    template<int Arch>
    int ExampleContext<Arch>::rgb_gamma_example() {
        std::cout << "=== NPPDx RGB Gamma Transforms Example (SM" << Arch << ") ===" << std::endl;
        // ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ = ~ =

        std::cout << "Image dimensions: " << width << "x" << height << std::endl;

        using GammaFwd_SDR = GammaPartial<gamma_dir::forward, transfer_fun::SDR>;
        using GammaInv_SDR = GammaPartial<gamma_dir::inverse, transfer_fun::SDR>;
        using GammaFwd_HLG = GammaPartial<gamma_dir::forward, transfer_fun::HLG>;
        using GammaInv_HLG = GammaPartial<gamma_dir::inverse, transfer_fun::HLG>;
        using GammaFwd_PQ  = GammaPartial<gamma_dir::forward, transfer_fun::PQ>;
        using GammaInv_PQ  = GammaPartial<gamma_dir::inverse, transfer_fun::PQ>;

        using launch_pipeline        = nppdx::pipeline_composer<args, RGBIngestPartial, GammaFwd_SDR, RGBExgestPartial>;
        constexpr dim3     block_dim = launch_pipeline::suggested_block_dim;
        const nppdx::uint2 image_size(width, height);
        const dim3         grid_dim  = launch_pipeline::calculate_launch_grid_dim(image_size, image_size);
        constexpr size_t   smem_size = launch_pipeline::shared_memory_size;

        // populate host vector with values from the image
        constexpr int        rgb_size = width * height * 3;
        std::vector<uint8_t> h_rgb24_input(rgb_size);

        std::vector<std::string> rgb_paths = {
            "images/cow_312x376.rgb24",                    // Build directory (preferred)
            "example/nppdx/images/cow_312x376.rgb24",      // From build directory to common images
            "../../../../common/images/cow_312x376.rgb24", // Fallback for manual builds
        };

        bool rgb_found = false;
        for (const auto& path : rgb_paths) {
            std::ifstream rgb_file(path, std::ios::binary);
            if (rgb_file) {
                rgb_file.read(reinterpret_cast<char*>(h_rgb24_input.data()), rgb_size);
                if (rgb_file.gcount() == rgb_size) {
                    std::cout << "Found RGB file at: " << path << std::endl;
                    std::cout << "Successfully loaded RGB24 file: " << rgb_size << " bytes" << std::endl;
                    rgb_found = true;
                    break;
                }
                rgb_file.close();
            }
        }

        if (!rgb_found) {
            std::cout << "RGB24 file not found, creating synthetic RGB data for testing" << std::endl;
            // Create SIMPLE TEST DATA like working example - solid color blocks

            // Test with simple solid colors that are easy to verify
            uint8_t test_colors[4][3] = {
                {0, 0, 0},       // Black
                {255, 255, 255}, // White
                {255, 0, 0},     // Red
                {0, 255, 0}      // Green
            };

            int block_size = width / 2; // 2x2 blocks for 4 colors
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    int block_x   = x / block_size;
                    int block_y   = y / block_size;
                    int color_idx = (block_y * 2 + block_x) % 4;

                    int idx                = (y * width + x) * 3;
                    h_rgb24_input[idx + 0] = test_colors[color_idx][0]; // R
                    h_rgb24_input[idx + 1] = test_colors[color_idx][1]; // G
                    h_rgb24_input[idx + 2] = test_colors[color_idx][2]; // B
                }
            }
        }

        std::cout << "Launch Config - Grid: " << grid_dim.x << "x" << grid_dim.y << ", Block: " << block_dim.x << "x"
                  << block_dim.y << std::endl;
        std::cout << "Shared memory: " << smem_size << " bytes per block" << std::endl;

        std::cout << "\n=== [EXAMPLE 1.1] : SDR Gamma Correctness === \n";
        do_gamma_test<GammaFwd_SDR, GammaInv_SDR>("SDR_correctness", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 1.2] : HLG Gamma Correctness === \n";
        do_gamma_test<GammaFwd_HLG, GammaInv_HLG>("HLG_correctness", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 1.3] : PQ Gamma Correctness === \n";
        do_gamma_test<GammaFwd_PQ, GammaInv_PQ>("PQ_correctness", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 2.1] : Apply SDR Gamma forward === \n";
        do_gamma_test<GammaFwd_SDR>("SDR_forward", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 2.2] : Apply HLG Gamma forward === \n";
        do_gamma_test<GammaFwd_HLG>("HLG_forward", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 2.3] : Apply PQ Gamma forward === \n";
        do_gamma_test<GammaFwd_PQ>("PQ_forward", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 3.1] : Apply SDR Gamma inverse === \n";
        do_gamma_test<GammaInv_SDR>("SDR_inverse", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 3.2] : Apply HLG Gamma inverse === \n";
        do_gamma_test<GammaInv_HLG>("HLG_inverse", h_rgb24_input);

        std::cout << "\n=== [EXAMPLE 3.3] : Apply PQ Gamma inverse === \n";
        do_gamma_test<GammaInv_PQ>("PQ_inverse", h_rgb24_input);

        std::cout << "\n=== NPPDx RGB Gamma Transforms Example Complete" << std::endl;

        return 0;
    }

} // namespace

//  Main function

int main() {
    // Use the DX-style SM runner to dispatch based on device architecture
    return common::run_example_with_sm<ExampleContext>();
}
