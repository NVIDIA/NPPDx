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

// Crop on ingest without the pipeline composer - the ingest reads a region of the source into registers
//
// One hand-written kernel, ingest (CoordMap: crop) -> exgest, on the register path, with a region inside the source
// that starts off the cell grid.
//
// The ingest takes the source's width and height and the region; the exgest, and any stage between them, work on
// an image of the region's size, and the launch grid covers it. Pixels outside the source replicate its edge.
// crop_example_shared_memory.cu does the same through a shared memory tile.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include <nppdx.hpp>
#include "../common.hpp"
#include "../common/example_sm_runner.hpp"

namespace {

    constexpr int kInputWidth  = 312;
    constexpr int kInputHeight = 376;

    template<typename IngestOp, typename ExgestOp>
    __global__ void crop_kernel(const uint8_t* input, uint8_t* output, int width, int height, nppdx::region crop) {
        float data[IngestOp::elements_per_thread];
        IngestOp().execute(input, data, width, height, crop);
        ExgestOp().execute(data, output, int(crop.size.x), int(crop.size.y));
    }

    // Counts the output pixels that differ from the source pixel at the region position, clamped to the source.
    int count_mismatches(const std::vector<uint8_t>& input, const std::vector<uint8_t>& output,
                         const nppdx::region& crop) {
        int mismatches = 0;
        for (int y = 0; y < int(crop.size.y); ++y) {
            for (int x = 0; x < int(crop.size.x); ++x) {
                const int sx = std::clamp(crop.offset.x + x, 0, kInputWidth - 1);
                const int sy = std::clamp(crop.offset.y + y, 0, kInputHeight - 1);
                for (int c = 0; c < 3; ++c) {
                    mismatches += output[(std::size_t(y) * crop.size.x + x) * 3 + c] !=
                                  input[(std::size_t(sy) * kInputWidth + sx) * 3 + c];
                }
            }
        }
        return mismatches;
    }

    template<int SM>
    struct crop_example {
        int operator()() {
            using common_args = decltype(nppdx::TileSize<32, 32>() + nppdx::Block() + nppdx::SM<SM>());
            using ingest_crop =
                decltype(nppdx::InputOutput<nppdx::input_output_direction::ingest>() +
                         nppdx::Ingest<nppdx::packing_format::rgb24, nppdx::CoordMap<>>() + common_args());
            using exgest = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest>() +
                                    nppdx::OutputFormat<nppdx::packing_format::rgb24>() + common_args());

            const std::vector<uint8_t> h_input = common::load_or_generate_rgb_test_data(kInputWidth, kInputHeight);
            common::DevBuf             d_input(h_input.size());
            CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), h_input.size(), cudaMemcpyHostToDevice));

            std::cout << "=== Crop Example (SM" << SM << ") ===\n";
            std::cout << "Input: " << kInputWidth << "x" << kInputHeight << " RGB24\n";

            // In source pixels: 200x160 at (57, 93).
            const nppdx::region crop {nppdx::int2 {57, 93}, nppdx::uint2 {200, 160}};
            const std::size_t   out_bytes = std::size_t(crop.size.x) * crop.size.y * 3;
            common::DevBuf      d_output(out_bytes);
            const dim3          grid_dim  = exgest::calculate_grid_dim(int(crop.size.x), int(crop.size.y));
            constexpr dim3      block_dim = ingest_crop::block_dim;
            crop_kernel<ingest_crop, exgest>
                <<<grid_dim, block_dim>>>(d_input.d_buf, d_output.d_buf, kInputWidth, kInputHeight, crop);
            CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

            std::vector<uint8_t> h_output(out_bytes);
            CUDA_CHECK_AND_EXIT(cudaMemcpy(h_output.data(), d_output.d_buf, out_bytes, cudaMemcpyDeviceToHost));
            const int mismatches = count_mismatches(h_input, h_output, crop);
            std::cout << "Register path: region " << crop.size.x << "x" << crop.size.y << " at " << crop.offset.x
                      << "," << crop.offset.y << ", grid " << grid_dim.x << "x" << grid_dim.y << ": "
                      << (mismatches == 0 ? "identical to the region of the input" : "MISMATCH") << '\n';

            std::cout << "Example " << (mismatches == 0 ? "succeeded" : "failed") << std::endl;
            return mismatches == 0 ? 0 : 1;
        }
    };

} // namespace

int main() {
    return common::run_example_with_sm<crop_example>();
}
