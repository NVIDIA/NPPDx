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

// Crop through the pipeline composer - the ingest reads a region of the source
//
// Pipeline:
//   ingest (CoordMap: crop) -> ExgestResize(2:1, lanczos3) -> exgest
//
// Every stage after the ingest sees an image the size of the region, and the launch grid covers it. The region may
// start anywhere, including outside the source; pixels outside the source replicate its edge.

#include <nppdx.hpp>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "../common.hpp"

namespace {

    constexpr unsigned int kInputWidth  = 312;
    constexpr unsigned int kInputHeight = 376;
    constexpr int          kCropX       = 57;
    constexpr int          kCropY       = 93;
    constexpr unsigned int kCropWidth   = 200;
    constexpr unsigned int kCropHeight  = 160;
    constexpr unsigned int kHalfWidth   = (kCropWidth + 1) / 2;
    constexpr unsigned int kHalfHeight  = (kCropHeight + 1) / 2;
    constexpr unsigned int kTileX       = 32;
    constexpr unsigned int kTileY       = 32;

    constexpr std::size_t rgb24_bytes(unsigned int width, unsigned int height) {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    }

    template<typename Pipeline, unsigned int NumThreads>
    __launch_bounds__(NumThreads) __global__
        void crop_pipeline_kernel(const std::uint8_t* input, std::uint8_t* half, std::uint8_t* full,
                                  nppdx::int2 input_size, nppdx::region crop) {
        extern __shared__ __align__(16) unsigned char smem[];
        auto                                          arena = nppdx::make_pipeline_arena<Pipeline>(smem);
        const nppdx::pipeline_input source {input, input_size, crop};
        const nppdx::int2           size = source.selected_size();
        nppdx::execute_pipeline<Pipeline>(
            arena, source, nppdx::pipeline_output {half, nppdx::int2 {(size.x + 1) / 2, (size.y + 1) / 2}},
            nppdx::pipeline_output {full, size});
    }

    template<int Arch>
    int crop_pipeline_example() {
        using namespace nppdx;

        using args = decltype(SM<Arch>() + TileSize<kTileX, kTileY>());

        using ingest_partial = decltype(InputOutput<input_output_direction::ingest>() +
                                        Ingest<packing_format::rgb24, CoordMap<>>());
        using resize_partial = decltype(InputOutput<input_output_direction::exgest_resize>() +
                                        ExgestResize<packing_format::rgb24, 2, 1, interpolation_method::lanczos3>());
        using exgest_partial =
            decltype(InputOutput<input_output_direction::exgest>() + OutputFormat<packing_format::rgb24>());

        using pipeline = pipeline_composer<args, ingest_partial, resize_partial, exgest_partial>;

        const nppdx::int2   input_size {int(kInputWidth), int(kInputHeight)};
        const nppdx::region crop {nppdx::int2 {kCropX, kCropY}, nppdx::uint2 {kCropWidth, kCropHeight}};

        auto h_input = common::load_or_generate_rgb_test_data(kInputWidth, kInputHeight);

        common::DevBuf d_input(rgb24_bytes(kInputWidth, kInputHeight));
        common::DevBuf d_half(rgb24_bytes(kHalfWidth, kHalfHeight));
        common::DevBuf d_full(rgb24_bytes(kCropWidth, kCropHeight));
        CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), h_input.size(), cudaMemcpyHostToDevice));

        constexpr size_t            smem_size   = pipeline::shared_memory_size;
        constexpr dim3              block_dim   = pipeline::suggested_block_dim;
        constexpr unsigned int      num_threads = block_dim.x * block_dim.y * block_dim.z;
        const nppdx::pipeline_input source {static_cast<const std::uint8_t*>(d_input.d_buf), input_size, crop};
        const dim3 grid_dim = pipeline::calculate_launch_grid_dim(source, nppdx::uint2(kCropWidth, kCropHeight));

        std::cout << "=== Crop pipeline Example (SM" << Arch << ") ===\n";
        std::cout << "Pipeline: ingest (crop) -> ExgestResize(2:1, lanczos3) -> exgest\n";
        std::cout << "Input: " << kInputWidth << "x" << kInputHeight << " RGB24, region " << kCropWidth << "x"
                  << kCropHeight << " at " << kCropX << "," << kCropY << '\n';
        std::cout << "Outputs: " << kHalfWidth << "x" << kHalfHeight << " and " << kCropWidth << "x" << kCropHeight
                  << " RGB24\n";
        std::cout << "Grid: " << grid_dim.x << "x" << grid_dim.y << " | Block: " << block_dim.x << "x" << block_dim.y
                  << "x" << block_dim.z << '\n';

        auto kernel_ptr = crop_pipeline_kernel<pipeline, num_threads>;
        CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

        kernel_ptr<<<grid_dim, block_dim, smem_size>>>(d_input.d_buf, d_half.d_buf, d_full.d_buf, input_size, crop);
        CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

        std::vector<std::uint8_t> h_half(rgb24_bytes(kHalfWidth, kHalfHeight));
        std::vector<std::uint8_t> h_full(rgb24_bytes(kCropWidth, kCropHeight));
        CUDA_CHECK_AND_EXIT(cudaMemcpy(h_half.data(), d_half.d_buf, h_half.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK_AND_EXIT(cudaMemcpy(h_full.data(), d_full.d_buf, h_full.size(), cudaMemcpyDeviceToHost));

        // The full-size output is the region itself.
        std::size_t mismatches = 0;
        for (unsigned int y = 0; y < kCropHeight; ++y) {
            const std::size_t from = (static_cast<std::size_t>(kCropY + y) * kInputWidth + kCropX) * 3u;
            mismatches += std::memcmp(&h_full[static_cast<std::size_t>(y) * kCropWidth * 3u], &h_input[from],
                                      static_cast<std::size_t>(kCropWidth) * 3u) != 0;
        }
        std::cout << "Full-size output vs the region of the input: " << (mismatches == 0 ? "identical" : "MISMATCH")
                  << '\n';

        common::write_output_file("cow_crop_pipeline_region.rgb", h_full.data(), h_full.size());
        common::write_output_file("cow_crop_pipeline_half.rgb", h_half.data(), h_half.size());
        std::cout << "Visual inspection: cow_crop_pipeline_region.rgb at " << kCropWidth << "x" << kCropHeight
                  << ", cow_crop_pipeline_half.rgb at " << kHalfWidth << "x" << kHalfHeight << '\n';

        return mismatches == 0 ? 0 : 1;
    }

    template<int Arch>
    struct crop_pipeline_example_functor {
        int operator()() const { return crop_pipeline_example<Arch>(); }
    };

} // namespace

int main() {
    return common::run_example_with_sm<crop_pipeline_example_functor>();
}
