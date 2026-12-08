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

// ExgestResize Example - NPPDx
// One ingest of the cow test image, written out at two sizes by two ExgestResizes in a hand-written kernel (no
// pipeline composer). The source is read once; each ExgestResize carries its own format, ratio and method.

#include <nppdx.hpp>
#include <nppdx/shared_memory.hpp>

#include <algorithm>
#include <iostream>
#include <vector>

#include "../common.hpp"
#include "../common/cpu_resize_reference.hpp"

// An ExgestResize may declare a temp buffer (see get_storage_config); it goes after the tile in shared memory.
template<typename Exgest>
inline constexpr bool has_temp_v = NPPDX_STD::tuple_size_v<nppdx::temp_of_t<Exgest>> > 0;

template<typename Exgest, typename Tile>
constexpr unsigned int shared_memory_for() {
    if constexpr (has_temp_v<Exgest>) {
        return nppdx::shared_memory::compute_total_tile_storage<Tile, nppdx::temp_storage_of_t<Exgest>>();
    } else {
        return nppdx::shared_memory::compute_total_tile_storage<Tile>();
    }
}

template<typename Exgest, typename Tile>
__device__ void exgest_resize(unsigned char* smem, const Tile& tile, uint8_t* output, int width, int height,
                              int out_width, int out_height) {
    if constexpr (has_temp_v<Exgest>) {
        using Temp = nppdx::temp_storage_of_t<Exgest>;
        // The temp buffer goes after the tile, where shared_memory_for counted it; the live tile is not sliced again.
        constexpr unsigned int temp_offset =
            nppdx::shared_memory::compute_total_tile_storage<Tile, Temp>() - Temp::required_bytes();
        auto temp = Temp::from_memory(smem + temp_offset);
        Exgest().execute(tile, temp, output, width, height, out_width, out_height);
    } else {
        Exgest().execute(tile, output, width, height, out_width, out_height);
    }
}

// =============================================================================
// NPPDx ExgestResize Kernel: Ingest -> ExgestResize (2:1) -> ExgestResize (2:3)
// =============================================================================

template<typename Ingest, typename Down, typename Up>
__global__ void exgest_resize_kernel(const uint8_t* input, uint8_t* down, uint8_t* up, int width, int height,
                                     int down_width, int down_height, int up_width, int up_height) {
    extern __shared__ __align__(16) unsigned char smem[];

    using tile_type = nppdx::input_storage_of_t<Ingest>;
    auto tile       = tile_type::from_memory(smem);

    // Step 1: Ingest the input tile with a halo that covers both filter windows
    Ingest().execute(input, tile, width, height);

    // Steps 2 and 3: each ExgestResize writes its own output straight from the tile; the tile itself is never resized
    exgest_resize<Down>(smem, tile, down, width, height, down_width, down_height);
    exgest_resize<Up>(smem, tile, up, width, height, up_width, up_height);
}

template<unsigned int J, unsigned int K>
bool validate(const char* name, const std::vector<uint8_t>& result, const std::vector<uint8_t>& reference) {
    std::cout << "\n--- " << name << " (" << J << ":" << K << ") against CPU reference ---" << std::endl;
    auto error_stats = common::check_error_detailed(result.data(), reference.data(), result.size(),
                                                    3,    // tolerance per pixel
                                                    20,   // max errors to print
                                                    2.0,  // max avg error threshold
                                                    1, 1, // block size (ignored)
                                                    true, // print summary
                                                    false // don't print all errors
    );
    std::cout << "Max pixel difference: " << error_stats.max_abs_error << std::endl;
    return error_stats.passed;
}

// =============================================================================
// Main Example Function
// =============================================================================

template<int Arch>
int exgest_resize_example() {
    std::cout << "=== NPPDx ExgestResize Example (SM" << Arch << ") ===" << std::endl;

    // Cow image dimensions
    constexpr int          width    = 312;
    constexpr int          height   = 376;
    constexpr unsigned int channels = 3;

    constexpr unsigned int tile_x = 32;
    constexpr unsigned int tile_y = 32;

    // Output 1: 2:1 downscale with radial Lanczos3. Output 2: 2:3 upscale with bicubic. J input pixels become K
    // output pixels.
    constexpr unsigned int down_j      = 2;
    constexpr unsigned int down_k      = 1;
    constexpr auto         down_method = nppdx::interpolation_method::lanczos3;
    constexpr unsigned int up_j        = 2;
    constexpr unsigned int up_k        = 3;
    constexpr auto         up_method   = nppdx::interpolation_method::bicubic;

    constexpr int down_width  = width * down_k / down_j;
    constexpr int down_height = height * down_k / down_j;
    constexpr int up_width    = width * up_k / up_j;
    constexpr int up_height   = height * up_k / up_j;

    // Each ExgestResize reads its filter window around the tile; the ingest halo is the larger of the two per side
    constexpr nppdx::uint2 tile = {tile_x, tile_y};
    constexpr nppdx::Halo4 down_halo =
        nppdx::resize_halo({down_j, down_k, down_method}, tile, nppdx::resize_cell_size());
    constexpr nppdx::Halo4 up_halo = nppdx::resize_halo({up_j, up_k, up_method}, tile, nppdx::resize_cell_size());
    constexpr nppdx::Halo4 halo      = nppdx::Halo4::max_of(down_halo, up_halo);

    using common_args = decltype(nppdx::TileSize<tile_x, tile_y>() + NPPDX_MAKE_HALO(nppdx::MemoryHalo, halo)() +
                                 nppdx::SM<Arch>() + nppdx::Block() + nppdx::BlockDim<256>());

    using ingest = decltype(nppdx::InputOutput<nppdx::input_output_direction::ingest>() +
                            nppdx::InputFormat<nppdx::packing_format::rgb24>() + common_args());

    using exgest_down = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest_resize>() +
                                 nppdx::ExgestResize<nppdx::packing_format::rgb24, down_j, down_k, down_method>() +
                                 NPPDX_MAKE_HALO(nppdx::CumulativeHalo, down_halo)() + common_args());

    using exgest_up = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest_resize>() +
                               nppdx::ExgestResize<nppdx::packing_format::rgb24, up_j, up_k, up_method>() +
                               NPPDX_MAKE_HALO(nppdx::CumulativeHalo, up_halo)() + common_args());

    using tile_type = nppdx::input_storage_of_t<ingest>;

    // The ExgestResizes run one after the other, so they share one temp buffer region
    constexpr unsigned int smem_size =
        (std::max)(shared_memory_for<exgest_down, tile_type>(), shared_memory_for<exgest_up, tile_type>());

    constexpr size_t input_size = size_t(width) * height * channels;
    constexpr size_t down_size  = size_t(down_width) * down_height * channels;
    constexpr size_t up_size    = size_t(up_width) * up_height * channels;

    std::cout << "Input: " << width << "x" << height << " RGB24" << std::endl;
    std::cout << "Output 1: " << down_width << "x" << down_height << " RGB24, 2:1 Lanczos3 (radial)" << std::endl;
    std::cout << "Output 2: " << up_width << "x" << up_height << " RGB24, 2:3 bicubic" << std::endl;
    std::cout << "Tile: " << tile_x << "x" << tile_y << " with halo=" << halo.left_top.x << "," << halo.right_bottom.x
              << "," << halo.left_top.y << "," << halo.right_bottom.y << std::endl;
    std::cout << "Shared memory: " << smem_size << " bytes per block" << std::endl;

    // Load cow test image
    std::vector<uint8_t> h_input = common::load_or_generate_rgb_test_data(width, height);

    common::DevBuf d_input(input_size);
    common::DevBuf d_down(down_size);
    common::DevBuf d_up(up_size);
    CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), input_size, cudaMemcpyHostToDevice));

    // The launch grid is the input tile grid, whatever the output sizes
    constexpr dim3 block_dim = ingest::block_dim;
    const dim3     grid_dim  = ingest::calculate_grid_dim(width, height);
    std::cout << "Grid: " << grid_dim.x << "x" << grid_dim.y << " | Block: " << block_dim.x << std::endl;

    auto kernel_ptr = exgest_resize_kernel<ingest, exgest_down, exgest_up>;
    CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    std::cout << "\nRunning NPPDx ExgestResize ..." << std::endl;
    kernel_ptr<<<grid_dim, block_dim, smem_size>>>(d_input.d_buf, d_down.d_buf, d_up.d_buf, width, height, down_width,
                                                   down_height, up_width, up_height);
    CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

    std::vector<uint8_t> h_down(down_size);
    std::vector<uint8_t> h_up(up_size);
    CUDA_CHECK_AND_EXIT(cudaMemcpy(h_down.data(), d_down.d_buf, down_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK_AND_EXIT(cudaMemcpy(h_up.data(), d_up.d_buf, up_size, cudaMemcpyDeviceToHost));

    std::cout << "\nGenerating CPU references ..." << std::endl;
    const auto ref_down = nppdx::example::cpu_reference::resize<down_j, down_k, down_method, channels, uint8_t>(
        h_input, width, height);
    const auto ref_up =
        nppdx::example::cpu_reference::resize<up_j, up_k, up_method, channels, uint8_t>(h_input, width, height);

    const bool down_passed = validate<down_j, down_k>("Output 1", h_down, ref_down);
    const bool up_passed   = validate<up_j, up_k>("Output 2", h_up, ref_up);

    // Write output files for visual inspection
    common::write_output_file("cow_exgest_resize_2x1_nppdx.rgb", h_down.data(), down_size);
    common::write_output_file("cow_exgest_resize_2x3_nppdx.rgb", h_up.data(), up_size);
    std::cout << "\nOutput dimensions: " << down_width << "x" << down_height << " and " << up_width << "x"
              << up_height << " (use raw RGB24 viewer)" << std::endl;

    const bool passed = down_passed && up_passed;
    std::cout << "\nResult: " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed ? 0 : 1;
}

template<int Arch>
struct exgest_resize_example_functor {
    int operator()() const { return exgest_resize_example<Arch>(); }
};

int main() {
    return common::run_example_with_sm<exgest_resize_example_functor>();
}
