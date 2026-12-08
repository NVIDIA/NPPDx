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

#ifndef NPPDX_DETAIL_DATABASE_EXGEST_RESIZE_IMPLEMENTATION_HPP
#define NPPDX_DETAIL_DATABASE_EXGEST_RESIZE_IMPLEMENTATION_HPP

#include "nppdx/detail/config.hpp"
#include "nppdx/detail/backend/resize/resize_generic.hpp"
#include "nppdx/detail/backend/resize/resize_specializations.hpp"
#include "nppdx/detail/database/cell_executor.hpp"
#include "nppdx/detail/database/input_output/input_output_operation_implementation.hpp"
#include "nppdx/detail/database/operation_common.hpp"
#include "nppdx/detail/database/thread_utils.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/operators/exgest_resize.hpp"
#include "nppdx/operators/tile_layout.hpp"
#include "nppdx/types.hpp"

namespace nppdx {
    namespace detail {

        // Each output cell is staged in registers and written via the chosen format's exgest function, requiring no
        // shared memory for the output.
        template<packing_format Format, uint J, uint K, interpolation_method Method, typename Layout, typename CellCfg,
                 int SM, int BlockThreads>
        class op_impl<ExgestResize<Format, J, K, Method>, Layout, CellCfg, SM, BlockThreads>
        {
            using Operation = ExgestResize<Format, J, K, Method>;
            using OpHelper  = OpImplHelper<Operation, Layout, CellCfg>;
            using InSlice   = typename OpHelper::TileStorageType::ChannelSliceType;

            static constexpr uint2 cell       = CellCfg::value.size;
            static constexpr uint2 in_nominal = Layout::value.nominal_size;
            static constexpr uint2 out_size =
                backend::resize::compute_resize_output_nominal_tile(in_nominal, cell, J, K);
            static constexpr bool  aligned = backend::resize::resize_tile_is_aligned(in_nominal, cell, J, K);
            static constexpr uint2 out_cell_count = aligned_cell_grid {out_size, cell}.cell_count();

            static constexpr uint2 cluster        = backend::resize::resize_cell_cluster(cell, K);
            static constexpr uint2 cluster_source = backend::resize::resize_cell_cluster_source(cell, J, K);
            static constexpr uint2 roles          = cluster / cell;
            static constexpr uint2 clusters       = out_size / cluster;
            static constexpr int2  max_lead = backend::resize::resize_max_cell_cluster_lead(in_nominal, cell, J, K);

            // The listed ratios gather with compile-time weights, one variant per cell position (role) within a cell
            // cluster; everything else takes the generic gather. Every cluster starts at phase 0, so a shingled tile
            // only moves where the clusters are read from.
            static constexpr bool compile_time_weights = backend::resize::has_compile_time_weights(J, K);

            // A variant per role grows the code with the role count, so past two roles every cell runs the same code
            // from a padded footprint and a role-indexed weight table instead.
            static constexpr bool role_table = compile_time_weights && roles.x * roles.y > 2;
            // Product kernels with more than two taps take 1D weights per role axis instead.
            static constexpr bool role_separable =
                role_table && (Method == interpolation_method::bicubic ||
                               Method == interpolation_method::lanczos3_separable);

            static_assert(halo_contains(Layout::CumulativeHalo::value,
                                        resize_halo(Operation::value.resize, in_nominal, cell)),
                          "ExgestResize cumulative halo must cover the filter windows of the tile's cell clusters");
            static_assert(backend::resize::covers_windows(Operation::value.resize, {InSlice::width, InSlice::height},
                                                          int2(Layout::MemoryHalo::value.left_top), int2(out_size),
                                                          max_lead),
                          "ExgestResize: the input tile does not cover the filter windows of the tile's cell clusters");

            static constexpr layout_props out_layout = {
                out_size,
                Halo4::make_empty(),
                Halo4::make_empty(),
                {in_nominal, cluster_source, cluster}};

        public:
            using TileStorageType     = typename OpHelper::TileStorageType;
            using TempTileStorageType = typename OpHelper::TempTileStorageType;

            // alpha is what is written to an alpha channel, in the output format's sample range.
            NPPDX_DECL_SD void execute(const TileStorageType& input_tile, uint8_t* output, int width, int height,
                                       int out_width, int out_height, float alpha) {
                const auto img_size = uint2 {uint(out_width), uint(out_height)};
                const auto layout   = get_minimum_image_layout</*Ingest=*/false, Format>(output, img_size);
                execute(input_tile, layout, width, height, out_width, out_height, alpha);
            }

            template<int N>
            NPPDX_DECL_SD void execute(const TileStorageType& input_tile, const ImageLayout<uint8_t, N>& output,
                                       int width, int height, int out_width, int out_height, float alpha) {
                using T        = typename OpHelper::processing_type;
                using executor = cell_executor<NPPDX_MAKE_UINT2D(out_cell_count)>;

                const uint2 img_size   = written_size(width, height, out_width, out_height);
                const int2  out_origin = output_origin();

                if constexpr (role_table) {
                    gather_role_cells(input_tile, output, img_size, out_origin, cell_cluster_lead(), alpha);
                } else if constexpr (compile_time_weights) {
                    gather_cells(input_tile, output, img_size, out_origin, cell_cluster_lead(), alpha,
                                 NPPDX_STD::make_integer_sequence<uint, roles.x * roles.y> {});
                } else {
                    const int2 base = int2(Layout::MemoryHalo::value.left_top) + cell_cluster_lead();
                    executor::template for_each_cell_idx</*Strided=*/true>([&](InnerCellIdx cell_idx) {
                        constexpr uint2         cell_ = cell;
                        T                       cell_registers[CellCfg::value.elements_per_cell()];
                        NPPCellData<CellCfg, T> cell_data(cell_registers);
                        const int2              cell_pos = cell_idx * int2(cell_);
                        for (uint py = 0; py < cell_.y; ++py) {
                            for (uint px = 0; px < cell_.x; ++px) {
                                const int2 p = int2(uint2 {px, py});
                                backend::resize::resize_2d_non_separable_to<J, K, Method, OpHelper::num_channels>(
                                    input_tile, cell_pos.x + p.x, cell_pos.y + p.y, base.x, base.y,
                                    [&](uint c, T value) { cell_data(p, int(c)) = value; });
                            }
                        }
                        (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(output, cell_registers, img_size,
                                                                                   out_origin + cell_pos, alpha);
                    });
                }

                // Stages after an ExgestResize may overwrite the tile it reads.
                __syncthreads();
            }

            NPPDX_DECL_SD void execute(const TileStorageType& input_tile, const TempTileStorageType& temp_tile,
                                       uint8_t* output, int width, int height, int out_width, int out_height,
                                       float alpha) {
                const auto img_size = uint2 {uint(out_width), uint(out_height)};
                const auto layout   = get_minimum_image_layout</*Ingest=*/false, Format>(output, img_size);
                execute(input_tile, temp_tile, layout, width, height, out_width, out_height, alpha);
            }

            // With the temp from get_storage_config. Past two roles, a temp of output-tile planes holds the first
            // channels, filled by output cells of K x K outputs (every phase once) while the role table gathers the
            // rest.
            template<int N>
            NPPDX_DECL_SD void execute(const TileStorageType& input_tile, const TempTileStorageType& temp_tile,
                                       const ImageLayout<uint8_t, N>& output, int width, int height, int out_width,
                                       int out_height, float alpha) {
                using TempSlice = typename TempTileStorageType::ChannelSliceType;
                if constexpr (role_table && !role_separable &&
                              TempTileStorageType::num_channels < OpHelper::num_channels &&
                              TempSlice::width == int(out_size.x) && TempSlice::height == int(out_size.y)) {
                    cached_channel_cells(input_tile, temp_tile, output,
                                         written_size(width, height, out_width, out_height), output_origin(),
                                         cell_cluster_lead(), alpha);
                } else {
                    execute_with_temp(input_tile, temp_tile, output, width, height, out_width, out_height, alpha);
                }
            }

        private:
            // Only the pixels that have source are written; the rest of a larger output is left untouched.
            NPPDX_DECL_SD uint2 written_size(int width, int height, int out_width, int out_height) {
                const uint2 sourced = backend::resize::resize_output_extent({uint(width), uint(height)}, J, K);
                return {uint(out_width) < sourced.x ? uint(out_width) : sourced.x,
                        uint(out_height) < sourced.y ? uint(out_height) : sourced.y};
            }

            // Where this tile's output starts in the output image.
            NPPDX_DECL_SD int2 output_origin() {
                constexpr auto out_layout_ = out_layout;
                return out_layout_.tile_origin(thread_utils::get_tile_idx());
            }

            // Distance from this tile's input origin forward to its first cell cluster; zero for aligned tiles.
            NPPDX_DECL_SD int2 cell_cluster_lead() {
                if constexpr (aligned) {
                    return int2::zero();
                } else {
                    constexpr uint2 nominal = in_nominal;
                    constexpr uint2 cell_   = cell;
                    return backend::resize::tile_cell_cluster_lead(nominal, cell_, J, K);
                }
            }

            // The tile is resized into the temp by the compute Resize's kernels, then stored a cell at a time.
            // Configurations those kernels do not cover ignore the temp.
            template<int N>
            NPPDX_DECL_SD void execute_with_temp(const TileStorageType&         input_tile,
                                                 const TempTileStorageType&     temp_tile,
                                                 const ImageLayout<uint8_t, N>& output, int width, int height,
                                                 int out_width, int out_height, float alpha) {
                namespace rs            = backend::resize;
                using TempSlice         = typename TempTileStorageType::ChannelSliceType;
                constexpr ResizeData rd = {J, K, Method};
                constexpr int2       offset = int2(Layout::MemoryHalo::value.left_top);
                constexpr int2       in     = {InSlice::width, InSlice::height};
                constexpr int2       temp   = {TempSlice::width, TempSlice::height};
                constexpr uint2      out_   = out_size;
                constexpr int2       out    = int2(out_);
                constexpr int2       lead_  = max_lead;
                constexpr uint       C      = OpHelper::num_channels;
                const int2           lead   = cell_cluster_lead();

                // Two-pass: the vertical partials in the temp, then each cell's horizontal pass in registers. Every
                // cell must see the same horizontal phases. A temp shorter than the output tile holds one band of
                // output rows at a time; the last band ends at the tile's last row, overlapping the one before it.
                // Coverage is checked at the largest lead; the kernels read from this tile's.
                constexpr bool use_two_pass =
                    roles.x == 1 && get_resize_pass_plan(rd) == resize_pass_plan::two_pass && temp.y > 0 &&
                    temp.y <= out.y && temp.y % int(cell.y) == 0 && temp.y % int(K) == 0 && out.y % int(K) == 0 &&
                    rs::separable::unit(rd, temp.y) > 0 && rs::separable::fits(rd, in, out, offset + lead_, {temp.x, out.y});
                [[maybe_unused]] constexpr rs::resize_path path =
                    all(temp == out) ? rs::choose_resize_path(rd, in, out, offset, C, true, lead_) : rs::resize_path::generic;

                if constexpr (use_two_pass) {
                    // A band starts at a multiple of K output rows, so its windows are output row 0's moved down by
                    // whole source rows.
                    constexpr int bands = (out.y + temp.y - 1) / temp.y;
                    for (int band = 0; band < bands; ++band) {
                        const int row = band < bands - 1 ? band * temp.y : out.y - temp.y;
                        rs::separable::vertical_pass<J, K, Method, C, offset.x, offset.y, out.x, temp.y>(
                            input_tile, temp_tile, lead + int2 {0, row * int(J) / int(K)});
                        horizontal_cells(temp_tile, output, width, height, out_width, out_height, lead, row, alpha);
                    }
                } else if constexpr (path == rs::resize_path::generic) {
                    execute(input_tile, output, width, height, out_width, out_height, alpha);
                } else {
                    // J:1 product kernels: units of one output column by one band of J source rows scatter their
                    // vertical partials into the temp, so the cells only copy out.
                    if constexpr (path == rs::resize_path::product_scatter) {
                        rs::scatter::resize_scatter_product<J, K, Method, C, offset.x, offset.y>(input_tile, temp_tile,
                                                                                                lead);
                    } else if constexpr (path == rs::resize_path::separable_gather) {
                        rs::separable::resize_gather<J, K, Method, C, offset.x, offset.y>(input_tile, temp_tile, lead);
                    } else if constexpr (path == rs::resize_path::scatter) {
                        rs::scatter::resize_scatter<J, K, Method, C, offset.x, offset.y>(input_tile, temp_tile, lead);
                    } else {
                        rs::output_cells::resize_output_cells<J, K, Method, C, offset.x, offset.y>(input_tile,
                                                                                                   temp_tile, lead);
                        __syncthreads();
                    }
                    store_cells(temp_tile, output, written_size(width, height, out_width, out_height), alpha);
                }
            }

            // Every cell of the output tile, from a temp holding all of it.
            template<int N>
            NPPDX_DECL_SD void store_cells(const TempTileStorageType& temp_tile, const ImageLayout<uint8_t, N>& output,
                                           uint2 img_size, float alpha) {
                using T                = typename OpHelper::processing_type;
                using executor         = cell_executor<NPPDX_MAKE_UINT2D(out_cell_count)>;
                const int2 out_origin = output_origin();
                executor::template for_each_cell_idx</*Strided=*/true>([&](InnerCellIdx cell_idx) {
                    constexpr uint2         cell_ = cell;
                    T                       cell_registers[CellCfg::value.elements_per_cell()];
                    NPPCellData<CellCfg, T> cell_data(cell_registers);
                    load_cell_from_tile(temp_tile, cell_data, cell_idx);
                    (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(output, cell_registers, img_size,
                                                                               out_origin + cell_idx * int2(cell_), alpha);
                });

                // Later stages may overwrite the tile it reads, and later ExgestResizes reuse the temp.
                __syncthreads();
            }

            template<int N>
            NPPDX_DECL_SD void cached_channel_cells(const TileStorageType&         input_tile,
                                                    const TempTileStorageType&     temp_tile,
                                                    const ImageLayout<uint8_t, N>& output, uint2 img_size,
                                                    int2 out_origin, int2 lead, float alpha) {
                namespace rs                = backend::resize;
                using T                     = typename OpHelper::processing_type;
                constexpr ResizeData rd     = {J, K, Method};
                constexpr uint       C      = OpHelper::num_channels;
                constexpr uint       M      = TempTileStorageType::num_channels;
                static_assert(M < C, "ExgestResize: the role table gathers at least one channel");
                constexpr int  B          = int(K);
                constexpr int2 halo       = int2(Layout::MemoryHalo::value.left_top);
                constexpr int  in_w       = InSlice::width;
                constexpr int  ws0        = rs::window_start(rd, 0);
                constexpr uint cells      = out_cell_count.x * out_cell_count.y;
                constexpr uint ocell_cols = out_size.x / uint(B);
                constexpr uint ocells     = ocell_cols * (out_size.y / uint(B));
                static_assert(out_size.x % uint(B) == 0 && out_size.y % uint(B) == 0,
                              "ExgestResize: the output tile must be whole output cells of K x K");

                const uint threads      = thread_utils::get_thread_count();
                const uint tid          = thread_utils::get_local_id();
                const uint cell_threads = cells < threads ? cells : threads;

                T                       cell_registers[CellCfg::value.elements_per_cell()];
                NPPCellData<CellCfg, T> cell_data(cell_registers);
                const auto              gather = [&](uint i) {
                    constexpr ResizeData rd_     = {J, K, Method};
                    constexpr uint2      cell_   = cell;
                    constexpr uint2      roles_  = roles;
                    constexpr uint2      source_ = cluster_source;
                    const int2           idx     = {int(i % out_cell_count.x), int(i / out_cell_count.x)};
                    const int            rx      = idx.x % int(roles_.x);
                    const int            ry      = idx.y % int(roles_.y);
                    const int sx = rs::output_cells::padded_start(rd_, int(cell_.x), int(roles_.x), rx);
                    const int sy = rs::output_cells::padded_start(rd_, int(cell_.y), int(roles_.y), ry);
                    const int src = (halo.y + lead.y + idx.y / int(roles_.y) * int(source_.y) + sy) * in_w + halo.x +
                                    lead.x + idx.x / int(roles_.x) * int(source_.x) + sx;
                    rs::output_cells::gather_role_cell<J, K, Method, C - M, int(cell_.x), int(cell_.y), int(roles_.x),
                                                       int(roles_.y), in_w, M>(
                        input_tile, src, ry * int(roles_.x) + rx,
                        [&](uint c, int px, int py, float value) { cell_data(int2 {px, py}, int(c)) = T(value); });
                };
                const auto fill = [&](uint first, uint stride) {
                    for (uint u = first; u < ocells; u += stride) {
                        const int ox  = int(u % ocell_cols);
                        const int oy  = int(u / ocell_cols);
                        const int src = (halo.y + lead.y + oy * int(J) + ws0) * in_w + halo.x + lead.x + ox * int(J) + ws0;
                        rs::output_cells::gather_output_cell<J, K, Method, M, B, B, 0, 0, in_w>(
                            input_tile, src, [&](uint c, int px, int py, float value) {
                                temp_tile.channel(c)(B * oy + py, B * ox + px) = value;
                            });
                    }
                };
                const auto store_fn = [&](uint i) {
                    constexpr uint2 cell_    = cell;
                    const int2      cell_pos = int2 {int(i % out_cell_count.x), int(i / out_cell_count.x)} * int2(cell_);
#pragma unroll
                    for (uint c = 0; c < M; ++c) {
#pragma unroll
                        for (uint py = 0; py < cell_.y; ++py) {
#pragma unroll
                            for (uint px = 0; px < cell_.x; ++px) {
                                cell_data(int2(uint2 {px, py}), int(c)) =
                                    temp_tile.channel(c)(cell_pos.y + int(py), cell_pos.x + int(px));
                            }
                        }
                    }
                    (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(output, cell_registers, img_size,
                                                                               out_origin + cell_pos, alpha);
                };

                // A thread holds at most one cell across the barrier; the threads past the cells fill the temp
                // meanwhile, or every thread fills it after its cell when there are no spare threads.
                if (tid < cell_threads) {
                    gather(tid);
                }
                if (cell_threads < threads) {
                    if (tid >= cell_threads) {
                        fill(tid - cell_threads, threads - cell_threads);
                    }
                } else {
                    fill(tid, threads);
                }
                __syncthreads();
                if (tid < cell_threads) {
                    store_fn(tid);
                }
                for (uint i = tid + threads; i < cells; i += threads) {
                    gather(i);
                    store_fn(i);
                }

                // Later stages may overwrite the tile it reads, and later ExgestResizes reuse the temp.
                __syncthreads();
            }

            // Pass 2 of the two-pass resize, a cell at a time: each output row's horizontal 1D pass over the vertical
            // partials, which sit at the input storage's column positions. The temp holds the band of output rows
            // starting at output row `row`.
            template<int N>
            NPPDX_DECL_SD void horizontal_cells(const TempTileStorageType& temp_tile, const ImageLayout<uint8_t, N>& output,
                                                int width, int height, int out_width, int out_height, int2 lead,
                                                int row, float alpha) {
                using T                    = typename OpHelper::processing_type;
                constexpr int   band_h     = TempTileStorageType::ChannelSliceType::height;
                constexpr uint2 band_cells = {out_cell_count.x, uint(band_h) / cell.y};
                using executor             = cell_executor<NPPDX_MAKE_UINT2D(band_cells)>;
                constexpr uint C           = OpHelper::num_channels;

                const uint2 img_size   = written_size(width, height, out_width, out_height);
                const int2  out_origin = output_origin();

                executor::template for_each_cell_idx</*Strided=*/true>([&](InnerCellIdx cell_idx) {
                    namespace rs                = backend::resize;
                    constexpr ResizeData rd     = {J, K, Method};
                    constexpr uint2      cell_   = cell;
                    constexpr uint2      source_ = cluster_source;
                    constexpr int        t       = rs::taps(rd);
                    constexpr int        temp_w  = TempTileStorageType::ChannelSliceType::width;
                    constexpr int        fx      = rs::footprint(rd, int(cell_.x));
                    constexpr int        x0      = int(Layout::MemoryHalo::value.left_top.x) + rs::window_start(rd, 0);
                    constexpr rs::separable::weights<J, K, Method, int(cell_.x)> WX =
                        rs::separable::make_weights<J, K, Method, int(cell_.x)>();

                    const int2 cell_pos = cell_idx * int2(cell_);
                    const int  col      = x0 + lead.x + cell_idx->x * int(source_.x);

                    T                       cell_registers[CellCfg::value.elements_per_cell()];
                    NPPCellData<CellCfg, T> cell_data(cell_registers);
#pragma unroll
                    for (uint c = 0; c < C; ++c) {
#pragma unroll
                        for (int py = 0; py < int(cell_.y); ++py) {
                            const float* row = rs::separable::channel_ptr<C>(temp_tile, c) +
                                               (cell_pos.y + py) * temp_w + col;
                            float v[fx];
#pragma unroll
                            for (int i = 0; i < fx; ++i) {
                                v[i] = row[i];
                            }
#pragma unroll
                            for (int px = 0; px < int(cell_.x); ++px) {
                                const int w0  = rs::window_offset(rd, px);
                                float     acc = 0.0f;
#pragma unroll
                                for (int i = 0; i < t; ++i) {
                                    acc = fmaf(WX.w[px][i], v[w0 + i], acc);
                                }
                                cell_data(int2 {px, py}, int(c)) = T(acc);
                            }
                        }
                    }
                    (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(
                        output, cell_registers, img_size, out_origin + cell_pos + int2 {0, row}, alpha);
                });

                // The next band, later stages and later ExgestResizes all overwrite what this pass reads.
                __syncthreads();
            }

            template<int N>
            NPPDX_DECL_SD void gather_role_cells(const TileStorageType& input_tile, const ImageLayout<uint8_t, N>& output,
                                                 uint2 img_size, int2 out_origin, int2 lead, float alpha) {
                using T        = typename OpHelper::processing_type;
                using executor = cell_executor<NPPDX_MAKE_UINT2D(out_cell_count)>;
                executor::template for_each_cell_idx</*Strided=*/true>([&](InnerCellIdx cell_idx) {
                    namespace rs                 = backend::resize;
                    constexpr ResizeData rd      = {J, K, Method};
                    constexpr uint2      cell_   = cell;
                    constexpr uint2      roles_  = roles;
                    constexpr uint2      source_ = cluster_source;
                    constexpr int2       halo    = int2(Layout::MemoryHalo::value.left_top);
                    constexpr int        in_w    = InSlice::width;
                    const int            rx      = cell_idx->x % int(roles_.x);
                    const int            ry      = cell_idx->y % int(roles_.y);
                    const int            sx      = rs::output_cells::padded_start(rd, int(cell_.x), int(roles_.x), rx);
                    const int            sy      = rs::output_cells::padded_start(rd, int(cell_.y), int(roles_.y), ry);
                    const int src = (halo.y + lead.y + cell_idx->y / int(roles_.y) * int(source_.y) + sy) * in_w +
                                    halo.x + lead.x + cell_idx->x / int(roles_.x) * int(source_.x) + sx;
                    const int2 cell_pos = cell_idx * int2(cell_);

                    T                       cell_registers[CellCfg::value.elements_per_cell()];
                    NPPCellData<CellCfg, T> cell_data(cell_registers);
                    const auto              store_fn = [&](uint c, int px, int py, float value) {
                        cell_data(int2 {px, py}, int(c)) = T(value);
                    };
                    if constexpr (role_separable) {
                        rs::separable::gather_role_cell<J, K, Method, OpHelper::num_channels, int(cell_.x),
                                                        int(cell_.y), int(roles_.x), int(roles_.y), in_w>(
                            input_tile, src, rx, ry, store_fn);
                    } else {
                        rs::output_cells::gather_role_cell<J, K, Method, OpHelper::num_channels, int(cell_.x),
                                                           int(cell_.y), int(roles_.x), int(roles_.y), in_w>(
                            input_tile, src, ry * int(roles_.x) + rx, store_fn);
                    }
                    (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(output, cell_registers, img_size,
                                                                               out_origin + cell_pos, alpha);
                });
            }

            // One unit per (role, cluster), role-major, so a tile with fewer clusters than threads still fills the block.
            template<int N, uint... R>
            NPPDX_DECL_SD void gather_cells(const TileStorageType& input_tile, const ImageLayout<uint8_t, N>& output,
                                            uint2 img_size, int2 out_origin, int2 lead, float alpha,
                                            NPPDX_STD::integer_sequence<uint, R...>) {
                constexpr uint2 n        = clusters;
                constexpr uint  per_role = n.x * n.y;
                constexpr uint  units    = per_role * sizeof...(R);

                for (uint u = thread_utils::get_local_id(); u < units; u += thread_utils::get_thread_count()) {
                    const uint role        = u / per_role;
                    const uint q           = u - role * per_role;
                    const int2 cluster_idx = {int(q % n.x), int(q / n.x)};
                    ((role == R ? (gather_cell<R>(input_tile, output, img_size, out_origin, lead, cluster_idx, alpha), 0) : 0),
                     ...);
                }
            }

            template<uint Role, int N>
            NPPDX_DECL_SD void gather_cell(const TileStorageType& input_tile, const ImageLayout<uint8_t, N>& output,
                                           uint2 img_size, int2 out_origin, int2 lead, int2 cluster_idx,
                                           float alpha) {
                namespace rs               = backend::resize;
                using T                    = typename OpHelper::processing_type;
                constexpr ResizeData rd    = {J, K, Method};
                constexpr uint2 cell_      = cell;
                constexpr uint2 cluster_   = cluster;
                constexpr uint2 source_    = cluster_source;
                constexpr int2  halo       = int2(Layout::MemoryHalo::value.left_top);
                constexpr int   in_w       = InSlice::width;
                constexpr int   ox         = int(Role % roles.x * cell_.x);
                constexpr int   oy         = int(Role / roles.x * cell_.y);
                constexpr int   sx         = rs::window_start(rd, ox);
                constexpr int   sy         = rs::window_start(rd, oy);

                const int2 cell_pos = cluster_idx * int2(cluster_) + int2 {ox, oy};
                const int  src      = (halo.y + lead.y + cluster_idx.y * int(source_.y) + sy) * in_w + halo.x +
                                lead.x + cluster_idx.x * int(source_.x) + sx;

                T                       cell_registers[CellCfg::value.elements_per_cell()];
                NPPCellData<CellCfg, T> cell_data(cell_registers);
                rs::output_cells::gather_output_cell<J, K, Method, OpHelper::num_channels, int(cell_.x), int(cell_.y),
                                                     ox, oy, in_w>(input_tile, src,
                                                                   [&](uint c, int px, int py, float value) {
                                                                       cell_data(int2 {px, py}, int(c)) = T(value);
                                                                   });
                (void)process_gmem_cell</*Ingest=*/false, Format, CellCfg>(output, cell_registers, img_size,
                                                                           out_origin + cell_pos, alpha);
            }
        };

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_DATABASE_EXGEST_RESIZE_IMPLEMENTATION_HPP
