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

#include <nppdx.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../common.hpp"

namespace pointwise_example {

    constexpr int tile_width  = 32;
    constexpr int tile_height = 16;
    constexpr int width       = 127;
    constexpr int height      = 65;

    template<typename IngestOp, typename GammaOp, typename PointwiseOp, typename ExgestOp>
    __global__ void user_defined_pointwise_function_kernel(const uint8_t* input, uint8_t* gamma_output,
                                                           uint8_t* pointwise_output, int image_width,
                                                           int image_height) {
        float gamma_pixels[IngestOp::elements_per_thread];
        float pointwise_pixels[IngestOp::elements_per_thread];

        IngestOp {}.execute(input, gamma_pixels, image_width, image_height);
#pragma unroll
        for (unsigned int i = 0; i < IngestOp::elements_per_thread; ++i) {
            pointwise_pixels[i] = gamma_pixels[i];
        }

        // Apply the built-in SDR gamma transform as a reference.
        GammaOp {}.execute(gamma_pixels, image_width, image_height);

        // Express the same per-pixel operation as a user-provided lambda.
        using Element = typename PointwiseOp::element_type;
        PointwiseOp {}.execute(pointwise_pixels, image_width, image_height, [](Element element) {
            constexpr float scale_to_unit   = 1.0f / 255.0f;
            constexpr float scale_from_unit = 255.0f;
            constexpr float beta            = 0.018053968510807f;
            constexpr float alpha           = 1.09929682680944f;
            constexpr float slope           = 4.5f;
            constexpr float exponent        = 0.45f;

#pragma unroll
            for (int channel = 0; channel < PointwiseOp::channel_count; ++channel) {
                float value = element[channel] * scale_to_unit;
                if (value > 0.0f && value < 1.0f) {
                    value = value < beta ? slope * value : alpha * __powf(value, exponent) - (alpha - 1.0f);
                }
                element[channel] = value * scale_from_unit;
            }
            return element;
        });

        ExgestOp {}.execute(gamma_pixels, gamma_output, image_width, image_height);
        ExgestOp {}.execute(pointwise_pixels, pointwise_output, image_width, image_height);
    }

    template<typename IngestOp, typename PointwiseOp, typename ExgestOp, typename Transform>
    __global__ void host_callable_pointwise_kernel(const uint8_t* input, uint8_t* output, int image_width,
                                                   int image_height, Transform transform) {
        float pixels[IngestOp::elements_per_thread];
        IngestOp {}.execute(input, pixels, image_width, image_height);
        PointwiseOp {}.execute(pixels, image_width, image_height, transform);
        ExgestOp {}.execute(pixels, output, image_width, image_height);
    }

    template<int ChannelCount>
    std::vector<uint8_t> make_input() {
        std::vector<uint8_t> input(static_cast<size_t>(width) * height * ChannelCount);

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t element = (static_cast<size_t>(y) * width + x) * ChannelCount;
                input[element + 0]   = static_cast<uint8_t>((3 * x + 5 * y) % 256);
                input[element + 1]   = static_cast<uint8_t>((7 * x + 2 * y + 31) % 256);
                input[element + 2]   = static_cast<uint8_t>((x + 11 * y + 73) % 256);
            }
        }

        return input;
    }

    template<int Arch>
    struct ExampleContext {
        int operator()() {
            using Base = decltype(nppdx::TileSize<tile_width, tile_height> {} + nppdx::SM<Arch> {} + nppdx::Block {});

            using Ingest    = decltype(nppdx::InputOutput<nppdx::input_output_direction::ingest> {} +
                                    nppdx::InputFormat<nppdx::packing_format::rgb24> {} + Base {});
            using Gamma     = decltype(nppdx::Function<nppdx::function::gamma> {} +
                                   nppdx::GammaTransform<nppdx::bit_depth::bpp_8u, nppdx::gamma_dir::forward,
                                                             nppdx::gamma_transfer_function::SDR> {} +
                                   Base {});
            using Pointwise = decltype(nppdx::Function<nppdx::function::pointwise> {} + Base {});
            using Exgest    = decltype(nppdx::InputOutput<nppdx::input_output_direction::exgest> {} +
                                    nppdx::OutputFormat<nppdx::packing_format::rgb24> {} + Base {});

            static_assert(Ingest::elements_per_thread == Gamma::elements_per_thread);
            static_assert(Gamma::elements_per_thread == Pointwise::elements_per_thread);
            static_assert(Pointwise::elements_per_thread == Exgest::elements_per_thread);

            const std::vector<uint8_t> input = make_input<Pointwise::channel_count>();
            std::vector<uint8_t>       gamma_output(input.size(), 0);
            std::vector<uint8_t>       pointwise_output(input.size(), 0);

            common::DevBuf device_input(input.size());
            common::DevBuf device_gamma_output(gamma_output.size());
            common::DevBuf device_pointwise_output(pointwise_output.size());

            CUDA_CHECK_AND_EXIT(cudaMemcpy(device_input.d_buf, input.data(), input.size(), cudaMemcpyHostToDevice));

            const dim3     grid  = Ingest::calculate_grid_dim(width, height);
            constexpr dim3 block = Ingest::block_dim;

            user_defined_pointwise_function_kernel<Ingest, Gamma, Pointwise, Exgest><<<grid, block>>>(
                device_input.d_buf, device_gamma_output.d_buf, device_pointwise_output.d_buf, width, height);
            CUDA_CHECK_AND_EXIT(cudaGetLastError());
            CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());
            CUDA_CHECK_AND_EXIT(cudaMemcpy(gamma_output.data(), device_gamma_output.d_buf, gamma_output.size(),
                                           cudaMemcpyDeviceToHost));
            CUDA_CHECK_AND_EXIT(cudaMemcpy(pointwise_output.data(), device_pointwise_output.d_buf,
                                           pointwise_output.size(), cudaMemcpyDeviceToHost));

            const bool gamma_matches = std::equal(gamma_output.begin(), gamma_output.end(), pointwise_output.begin());

            using Element           = typename Pointwise::element_type;
            const float white_level = 255.0f;
            // NVCC requires --extended-lambda for this host-created CUDA lambda.
            const auto invert = [white_level] __host__ __device__(Element element) {
                for (int channel = 0; channel < Pointwise::channel_count; ++channel) {
                    element[channel] = white_level - element[channel];
                }
                return element;
            };
            host_callable_pointwise_kernel<Ingest, Pointwise, Exgest>
                <<<grid, block>>>(device_input.d_buf, device_pointwise_output.d_buf, width, height, invert);
            CUDA_CHECK_AND_EXIT(cudaGetLastError());
            CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());
            CUDA_CHECK_AND_EXIT(cudaMemcpy(pointwise_output.data(), device_pointwise_output.d_buf,
                                           pointwise_output.size(), cudaMemcpyDeviceToHost));

            const bool inversion_matches = std::equal(
                input.begin(), input.end(), pointwise_output.begin(),
                [white_level](uint8_t original, uint8_t actual) { return actual == white_level - original; });
            const bool passed = gamma_matches && inversion_matches;

            std::cout << "NPPDx user-defined Pointwise function example (SM" << Arch << ")\n"
                      << "Image: " << width << "x" << height << '\n'
                      << "Built-in and lambda SDR gamma outputs: " << (gamma_matches ? "MATCH" : "DIFFER") << '\n'
                      << "Host-created lambda and CPU inversion outputs: " << (inversion_matches ? "MATCH" : "DIFFER")
                      << '\n'
                      << "Verification: " << (passed ? "PASSED" : "FAILED") << std::endl;

            return passed ? 0 : 1;
        }
    };

} // namespace pointwise_example

int main() {
    return common::run_example_with_sm<pointwise_example::ExampleContext>();
}
