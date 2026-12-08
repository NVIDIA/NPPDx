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

// Manual trunk + branch example.
//
// This demonstrates a common shared-memory trunk:
//   ingest -> box_blur -> branch
//                         |- gamma(SDR) -> exgest full size
//                         |- gamma(HLG) -> exgest full size
//                         \- resize     -> exgest miniature
//
// The current pipeline_composer is still linear, so the branching schedule is
// assembled manually inside the kernel. We still reuse pipeline_composer to:
//   1. finalize the execution types for each stage
//   2. derive the shared-memory storage contracts for trunk and branches
//
// The key trick is that the common trunk storage is finalized against the
// resize branch, then the same trunk-sized storage is reused in-place by the
// gamma branches. Because gamma is currently in-place only, we keep one extra
// blurred copy so we can produce two gamma variants from the same trunk.

#include <nppdx.hpp>

#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "../common.hpp"

namespace {

    constexpr unsigned int kInputWidth  = 312;
    constexpr unsigned int kInputHeight = 376;
    constexpr unsigned int kTileX       = 16;
    constexpr unsigned int kTileY       = 16;
    constexpr unsigned int kMiniWidth   = kInputWidth / 2u;
    constexpr unsigned int kMiniHeight  = kInputHeight / 2u;

    // Helper function to compute the number of bytes in an RGB24 image.
    constexpr std::size_t rgb24_bytes(unsigned int width, unsigned int height) {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    }

    template<typename Exec>
    void print_exec_summary(const char* label) {
        std::cout << label << '\n'
                  << "  tile=" << Exec::tile_size_x << "x" << Exec::tile_size_y
                  << ", effective=" << Exec::effective_tile_x << "x" << Exec::effective_tile_y
                  << ", block=" << Exec::block_dim.x << "x" << Exec::block_dim.y << "x" << Exec::block_dim.z << '\n';
    }

    template<typename Storage>
    void print_storage_summary(const char* label) {
        std::cout << label << '\n'
                  << "  effective=" << Storage::ChannelSliceType::width << "x" << Storage::ChannelSliceType::height
                  << ", channels=" << Storage::num_channels << ", bytes=" << Storage::required_bytes() << '\n';
    }

    template<typename TrunkIngestExec, typename TrunkBlurExec, typename GammaSDRExec, typename GammaHLGExec,
             typename FullExgestExec, typename ResizeExec, typename MiniExgestExec, typename TrunkScratchStorage,
             typename TrunkSharedStorage, typename ResizeOutputStorage, unsigned int NumThreads>
    __launch_bounds__(NumThreads) __global__
        void multi_output_same_kernel(const std::uint8_t* input, std::uint8_t* gamma_sdr_output,
                                      std::uint8_t* gamma_hlg_output, std::uint8_t* miniature_output,
                                      unsigned int input_width, unsigned int input_height, unsigned int mini_width,
                                      unsigned int mini_height) {
        extern __shared__ __align__(16) unsigned char smem[];

        auto [trunk_scratch, trunk_shared, resize_output] =
            nppdx::shared_memory::slice_into_tile_storage<TrunkScratchStorage, TrunkSharedStorage,
                                                          ResizeOutputStorage>(smem);

        TrunkIngestExec().execute(input, trunk_scratch, int(input_width), int(input_height));
        TrunkBlurExec().execute(trunk_scratch, trunk_shared, int(input_width), int(input_height));

        ResizeExec().execute(trunk_shared, resize_output, int(input_width), int(input_height));
        MiniExgestExec().execute(resize_output, miniature_output, int(mini_width), int(mini_height));

        nppdx::shared_memory::copy_tile_storage(trunk_shared, trunk_scratch);

        GammaSDRExec().execute(trunk_shared, int(input_width), int(input_height));
        FullExgestExec().execute(trunk_shared, gamma_sdr_output, int(input_width), int(input_height));

        GammaHLGExec().execute(trunk_scratch, int(input_width), int(input_height));
        FullExgestExec().execute(trunk_scratch, gamma_hlg_output, int(input_width), int(input_height));
    }

    template<int Arch>
    int multi_output_same_kernel_example() {
        using namespace nppdx;

        using args = decltype(SM<Arch>() + TileSize<kTileX, kTileY>() + BlockDim<256, 1, 1>());

        using ingest_partial =
            decltype(InputOutput<input_output_direction::ingest>() + InputFormat<packing_format::rgb24>());
        using blur_partial = decltype(Function<function::box_blur>() + BoxBlur<3, 3>());
        using gamma_sdr_partial =
            decltype(Function<function::gamma>() +
                     GammaTransform<bit_depth::bpp_8u, gamma_dir::forward, gamma_transfer_function::SDR>());
        using gamma_hlg_partial =
            decltype(Function<function::gamma>() +
                     GammaTransform<bit_depth::bpp_8u, gamma_dir::forward, gamma_transfer_function::HLG>());
        using resize_partial =
            decltype(Function<function::resize>() + Resize<2, 1, interpolation_method::lanczos3_separable>());
        using full_exgest_partial =
            decltype(InputOutput<input_output_direction::exgest>() + OutputFormat<packing_format::rgb24>());
        using mini_exgest_partial =
            decltype(InputOutput<input_output_direction::exgest>() + OutputFormat<packing_format::rgb24>());

        using trunk_pipeline = pipeline_composer<args, ingest_partial, blur_partial, resize_partial>;
        using resize_branch  = pipeline_composer<args, blur_partial, resize_partial, mini_exgest_partial>;

        using trunk_ingest_exec = pipeline_execution_t<trunk_pipeline, 0>;
        using trunk_blur_exec   = pipeline_execution_t<trunk_pipeline, 1>;
        using resize_exec       = pipeline_execution_t<trunk_pipeline, 2>;
        using mini_exgest_exec  = pipeline_execution_t<resize_branch, 2>;

        using trunk_storage         = pipeline_domain_storage_t<trunk_pipeline, 0>;
        using resize_output_storage = pipeline_domain_storage_t<trunk_pipeline, 1>;
        using resize_branch_storage = pipeline_domain_storage_t<resize_branch, 0>;
        using resize_branch_output  = pipeline_domain_storage_t<resize_branch, 1>;

        constexpr unsigned int trunk_memory_halo_l = static_cast<unsigned int>(trunk_pipeline::input_halo.left_top.x);
        constexpr unsigned int trunk_memory_halo_r =
            static_cast<unsigned int>(trunk_pipeline::input_halo.right_bottom.x);
        constexpr unsigned int trunk_memory_halo_t = static_cast<unsigned int>(trunk_pipeline::input_halo.left_top.y);
        constexpr unsigned int trunk_memory_halo_b =
            static_cast<unsigned int>(trunk_pipeline::input_halo.right_bottom.y);

        // Keep the full-size branches on the trunk's tile and shared-memory halo.
        using trunk_branch_args = decltype(args() +
                                           MemoryHalo<Int2D<trunk_memory_halo_l, trunk_memory_halo_t>,
                                                      Int2D<trunk_memory_halo_r, trunk_memory_halo_b>>() +
                                           EmptyCumulativeHalo());

        using gamma_sdr_exec   = decltype(gamma_sdr_partial() + trunk_branch_args() + Block());
        using gamma_hlg_exec   = decltype(gamma_hlg_partial() + trunk_branch_args() + Block());
        using full_exgest_exec = decltype(full_exgest_partial() + trunk_branch_args() + Block());

        static_assert(NPPDX_STD::is_same_v<trunk_storage, resize_branch_storage>,
                      "Common trunk storage must exactly match the resize branch input contract");
        static_assert(NPPDX_STD::is_void_v<pipeline_stage_temp_storage_t<trunk_pipeline, 2>>,
                      "A 2:1 separable Lanczos3 resize runs in registers and takes no temp");
        static_assert(NPPDX_STD::is_same_v<resize_output_storage, resize_branch_output>,
                      "Resize output storage must match between the trunk finalization and the resize branch");
        static_assert(NPPDX_STD::is_same_v<typename NPPDX_STD::tuple_element<0, inputs_of_t<gamma_sdr_exec>>::type,
                                           trunk_storage> &&
                          NPPDX_STD::is_same_v<typename NPPDX_STD::tuple_element<0, inputs_of_t<gamma_hlg_exec>>::type,
                                               trunk_storage>,
                      "Both gamma variants should execute directly in-place on the trunk storage");
        static_assert(NPPDX_STD::is_same_v<typename NPPDX_STD::tuple_element<0, inputs_of_t<full_exgest_exec>>::type,
                                           trunk_storage>,
                      "Full-size exgest should read directly from the trunk storage");
        // Branches preserve the trunk beyond the linear resize stage, so they intentionally use
        // separate manual allocations instead of the composer's reused linear arena.
        static_assert(trunk_pipeline::shared_memory_size <=
                          shared_memory::compute_total_tile_storage<trunk_storage, trunk_storage,
                                                                    resize_output_storage>(),
                      "The explicit branch storage budget must cover the linear trunk working set");


        constexpr dim3         block_dim   = trunk_pipeline::suggested_block_dim;
        constexpr unsigned int num_threads = block_dim.x * block_dim.y * block_dim.z;
        constexpr unsigned int smem_size =
            shared_memory::compute_total_tile_storage<trunk_storage, trunk_storage, resize_output_storage>();
        const dim3 grid_dim = trunk_pipeline::calculate_launch_grid_dim(nppdx::uint2(kInputWidth, kInputHeight),
                                                                        nppdx::uint2(kMiniWidth, kMiniHeight));

        auto h_input = common::load_or_generate_rgb_test_data(kInputWidth, kInputHeight);

        common::DevBuf d_input(rgb24_bytes(kInputWidth, kInputHeight));
        common::DevBuf d_gamma_sdr(rgb24_bytes(kInputWidth, kInputHeight));
        common::DevBuf d_gamma_hlg(rgb24_bytes(kInputWidth, kInputHeight));
        common::DevBuf d_miniature(rgb24_bytes(kMiniWidth, kMiniHeight));

        CUDA_CHECK_AND_EXIT(cudaMemcpy(d_input.d_buf, h_input.data(), h_input.size(), cudaMemcpyHostToDevice));

        std::cout << "=== Manual Trunk + Branch Example (SM" << Arch << ") ===\n";
        std::cout << "Input image: cow " << kInputWidth << "x" << kInputHeight << " RGB24\n";
        std::cout << "One kernel launch produces:\n"
                  << "  1. box-blurred + gamma SDR full-size output\n"
                  << "  2. box-blurred + gamma HLG full-size output\n"
                  << "  3. box-blurred + resized miniature\n";

        print_exec_summary<trunk_ingest_exec>("Common trunk stage 0: ingest");
        print_exec_summary<trunk_blur_exec>("Common trunk stage 1: box_blur");
        print_exec_summary<gamma_sdr_exec>("Gamma SDR branch: gamma(SDR)");
        print_exec_summary<gamma_hlg_exec>("Gamma HLG branch: gamma(HLG)");
        print_exec_summary<resize_exec>("Resize branch: resize(2:1)");

        std::cout << "Manual shared-memory plan:\n";
        print_storage_summary<trunk_storage>("  slot 0: ingest scratch, then preserved copy for gamma(HLG)");
        print_storage_summary<trunk_storage>("  slot 1: shared blurred trunk, then reused in-place for gamma(SDR)");
        print_storage_summary<resize_output_storage>("  slot 2: resize output");
        std::cout << "  total=" << smem_size << " bytes\n";
        std::cout << "  note: gamma is in-place, so we keep one duplicate blurred trunk to produce two variants\n";
        std::cout << "Grid: " << grid_dim.x << "x" << grid_dim.y << " | Block: " << block_dim.x << "x" << block_dim.y
                  << "x" << block_dim.z << '\n';

        auto kernel_ptr =
            multi_output_same_kernel<trunk_ingest_exec, trunk_blur_exec, gamma_sdr_exec, gamma_hlg_exec,
                                     full_exgest_exec, resize_exec, mini_exgest_exec, trunk_storage, trunk_storage,
                                     resize_output_storage, num_threads>;
        CUDA_CHECK_AND_EXIT(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

        kernel_ptr<<<grid_dim, block_dim, smem_size>>>(d_input.d_buf, d_gamma_sdr.d_buf, d_gamma_hlg.d_buf,
                                                       d_miniature.d_buf, kInputWidth, kInputHeight, kMiniWidth,
                                                       kMiniHeight);
        CUDA_CHECK_AND_EXIT(cudaDeviceSynchronize());

        std::vector<std::uint8_t> h_gamma_sdr(rgb24_bytes(kInputWidth, kInputHeight));
        std::vector<std::uint8_t> h_gamma_hlg(rgb24_bytes(kInputWidth, kInputHeight));
        std::vector<std::uint8_t> h_miniature(rgb24_bytes(kMiniWidth, kMiniHeight));

        CUDA_CHECK_AND_EXIT(
            cudaMemcpy(h_gamma_sdr.data(), d_gamma_sdr.d_buf, h_gamma_sdr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK_AND_EXIT(
            cudaMemcpy(h_gamma_hlg.data(), d_gamma_hlg.d_buf, h_gamma_hlg.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK_AND_EXIT(
            cudaMemcpy(h_miniature.data(), d_miniature.d_buf, h_miniature.size(), cudaMemcpyDeviceToHost));


        common::write_output_file("cow_blur_gamma_sdr.rgb", h_gamma_sdr.data(), h_gamma_sdr.size());
        common::write_output_file("cow_blur_gamma_hlg.rgb", h_gamma_hlg.data(), h_gamma_hlg.size());
        common::write_output_file("cow_blur_miniature.rgb", h_miniature.data(), h_miniature.size());

        std::cout << "Visual inspection sizes:\n"
                  << "  cow_blur_gamma_sdr.rgb: " << kInputWidth << "x" << kInputHeight << '\n'
                  << "  cow_blur_gamma_hlg.rgb: " << kInputWidth << "x" << kInputHeight << '\n'
                  << "  cow_blur_miniature.rgb: " << kMiniWidth << "x" << kMiniHeight << '\n';

        return 0;
    }

    template<int Arch>
    struct multi_output_same_kernel_example_functor {
        int operator()() const { return multi_output_same_kernel_example<Arch>(); }
    };

} // namespace

int main() {
    return common::run_example_with_sm<multi_output_same_kernel_example_functor>();
}
