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

#ifndef NPPDX_DETAIL_DATABASE_INPUT_OUTPUT_COORD_MAP_INGEST_HPP
#define NPPDX_DETAIL_DATABASE_INPUT_OUTPUT_COORD_MAP_INGEST_HPP

#include "nppdx/detail/config.hpp"
#include "nppdx/detail/backend/texture/texture_operations.hpp"
#include "nppdx/detail/database/cell_executor.hpp"
#include "nppdx/detail/database/cell_map.hpp"
#include "nppdx/detail/database/input_output/input_output_operation_implementation.hpp"
#include "nppdx/detail/database/region.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/types.hpp"

#include NPPDX_STD_INCLUDE_TYPE_TRAITS
#include NPPDX_STD_INCLUDE_UTILITY

namespace nppdx {
    namespace detail {

        // Ingest through a CoordMap, for generic_ingest's execute() overloads that take the map's parameters. Source
        // cells stay anchored to source (0, 0); a crop reads the ones its region covers.
        template<packing_format Format, typename Layout, typename CellCfg>
        struct coord_map_ingest {
            using traits = IngestExgestOpImplHelper<InputFormat<Format>, Layout, CellCfg>;

            // The caller checks the register-ingest constraints.
            template<typename Source, typename T>
            NPPDX_DECL_SFD void crop_to_registers(const Source& input, T* output, int width, int height,
                                                  const region& crop) {
                if (!crop_reads_source(crop, width, height)) {
                    for (uint i = 0; i < traits::cell_cfg.elements_per_cell(); ++i) {
                        output[i] = T(0);
                    }
                    return;
                }
                const int2 origin = saturated_crop_origin(crop.offset);

                using executor = typename traits::template executor_type<T>;
                // An origin on the cell grid makes every cell of the crop one source cell.
                if (origin.x % int(traits::cell_size.x) == 0 && origin.y % int(traits::cell_size.y) == 0) {
                    executor::template for_each_cell_idx</*Strided=*/false>([&](InnerCellIdx cell_idx) {
                        const auto grid_helper = traits::get_grid_helper();
                        load_source_cell(input, output, uint2 {uint(width), uint(height)},
                                         grid_helper.global_pos(cell_idx) + origin);
                    });
                    return;
                }
                executor::template for_each_cell_idx</*Strided=*/false>([&](InnerCellIdx cell_idx) {
                    constexpr auto cell_size   = copy(traits::cell_size);
                    const auto     grid_helper = traits::get_grid_helper(origin);
                    const auto&    grid        = grid_helper.grid;
                    // The position of a cell's first pixel inside the source cell it starts in. Tiles start on the
                    // cell grid, so it is the same in every thread of the launch.
                    const int2 phase_xy = grid.covered_region.offset - *grid.outer_cell_pos(InnerCellIdx(int2::zero()));
                    const int2 first_cell_pos = grid_helper.global_pos(cell_idx);
                    const uint2 img_size {uint(width), uint(height)};
                    const uint  phase = uint(phase_xy.y) * cell_size.x + uint(phase_xy.x);
                    copy_from_cell<0, 0>(input, output, img_size, first_cell_pos, phase);
                    if (phase_xy.x != 0) {
                        copy_from_cell<1, 0>(input, output, img_size, first_cell_pos, phase);
                    }
                    if (phase_xy.y != 0) {
                        copy_from_cell<0, 1>(input, output, img_size, first_cell_pos, phase);
                    }
                    if (phase_xy.x != 0 && phase_xy.y != 0) {
                        copy_from_cell<1, 1>(input, output, img_size, first_cell_pos, phase);
                    }
                });
            }

            template<typename Source>
            NPPDX_DECL_SFD void crop_to_tile(const Source& input, const typename traits::TileStorageType& output_tile,
                                             int width, int height, const region& crop) {
                using aligned_executor = typename traits::template executor_type<typename traits::processing_type>;
                constexpr uint2 max_cell_count =
                    traits::layout.memory_size().ceil_div(traits::cell_size) + uint2 {1u, 1u};
                const uint2 img_size {uint(width), uint(height)};
                const int2  origin = saturated_crop_origin(crop.offset);

                if (!crop_reads_source(crop, width, height)) {
                    cells_to_tile<aligned_executor, /*Read=*/false>(input, output_tile, img_size,
                                                                    traits::get_grid_helper(), int2::zero());
                } else if (origin.x % int(traits::cell_size.x) == 0 && origin.y % int(traits::cell_size.y) == 0) {
                    // On the cell grid the source cells coincide with the tile's cells, as in the plain ingest.
                    cells_to_tile<aligned_executor, /*Read=*/true>(input, output_tile, img_size,
                                                                   traits::get_grid_helper(), origin);
                } else {
                    cells_to_tile<cell_executor<NPPDX_MAKE_UINT2D(max_cell_count)>, /*Read=*/true>(
                        input, output_tile, img_size, traits::get_grid_helper(origin), int2::zero());
                }
                __syncthreads();
            }

        private:
            // Stores the cells the executor covers into the tile: the source cell at the grid position plus shift,
            // or zeros when Read is false.
            template<typename Executor, bool Read, typename Source, typename GridHelper>
            NPPDX_DECL_SFD void cells_to_tile(const Source& input, const typename traits::TileStorageType& output_tile,
                                              uint2 img_size, const GridHelper& grid_helper, int2 shift) {
                using internal_processing_type = typename traits::processing_type;
                Executor::template for_each_cell_idx</*Strided=*/true>([&](InnerCellIdx cell_idx) {
                    internal_processing_type cell_registers[traits::cell_cfg.elements_per_cell()];
                    if constexpr (Read) {
                        load_source_cell(input, cell_registers, img_size, grid_helper.global_pos(cell_idx) + shift);
                    } else {
                        for (auto& value : cell_registers) {
                            value = internal_processing_type(0);
                        }
                    }
                    NPPCellData<CellCfg, internal_processing_type> cell_data(cell_registers);
                    store_cell_to_tile_clipped(cell_data, output_tile, grid_helper.smem_pos(cell_idx),
                                               Layout::value.memory_size());
                });
            }

            // Loads the source cell at cell_pos, a multiple of the cell size, into cell.
            template<typename T, int N>
            NPPDX_DECL_SFD void load_source_cell(const ImageLayout<const uint8_t, N>& input, T* cell, uint2 img_size,
                                                 int2 cell_pos) {
                (void)process_gmem_cell</*Ingest=*/true, Format, CellCfg>(input, cell, img_size, cell_pos, alpha_min(Format));
            }

            template<typename T, int NumHandles>
            NPPDX_DECL_SFD void load_source_cell(const TexObjPlanes<NumHandles>& input, T* cell, uint2 img_size,
                                                 int2 cell_pos) {
                using Backend = backend::texture_handle_backend<Format, NumHandles>;
                static_assert(Backend::is_implemented, "Texture ingest not implemented for this format/topology");
                static_assert(NumHandles == packing_format_helper<Format>::props.planes || NumHandles == 1,
                              "Handle count must equal the plane count (per-plane) or 1 (stacked/packed)");
                constexpr uint2         cell_size = CellCfg::value.size;
                NPPCellData<CellCfg, T> cell_data(cell);
                const int2              cell_idx = cell_pos / int2(cell_size);
                Backend::tex_load(input.value, cell_data, cell_idx.x, cell_idx.y, img_size.x, img_size.y);
            }

            template<int Phase, typename Fn>
            NPPDX_DECL_SFD void select_phase(uint phase, Fn&& fn) {
                if constexpr (Phase + 1 < int(traits::cell_size.x * traits::cell_size.y)) {
                    if (phase == uint(Phase)) {
                        fn(NPPDX_STD::integral_constant<int, Phase> {});
                    } else {
                        select_phase<Phase + 1>(phase, NPPDX_STD::forward<Fn>(fn));
                    }
                } else {
                    fn(NPPDX_STD::integral_constant<int, Phase> {});
                }
            }

            // Loads the source cell (DX, DY) cells from the one at first_cell_pos and copies the part of it the cell
            // covers.
            template<int DX, int DY, typename Source, typename T>
            NPPDX_DECL_SFD void copy_from_cell(const Source& input, T* output, uint2 img_size, int2 first_cell_pos,
                                               uint phase) {
                constexpr int cw = int(traits::cell_size.x);
                constexpr int ch = int(traits::cell_size.y);
                T             source[traits::cell_cfg.elements_per_cell()];
                load_source_cell(input, source, img_size, first_cell_pos + int2 {DX * cw, DY * ch});
                select_phase<0>(phase, [&](auto p) {
                    constexpr int value = decltype(p)::value;
                    copy_overlap<value % cw, value / cw, DX, DY>(source, output);
                });
            }

            // The part of source cell (DX, DY) that a cell starting at (PX, PY) inside source cell (0, 0) covers.
            // Every register index is a constant.
            template<int PX, int PY, int DX, int DY, typename T>
            NPPDX_DECL_SFD void copy_overlap(const T* source, T* output) {
                constexpr int cw     = int(traits::cell_size.x);
                constexpr int ch     = int(traits::cell_size.y);
                constexpr int x0     = DX == 0 ? 0 : cw - PX;
                constexpr int x1     = DX == 0 ? cw - PX : cw;
                constexpr int y0     = DY == 0 ? 0 : ch - PY;
                constexpr int y1     = DY == 0 ? ch - PY : ch;
                constexpr int pixels = cw * ch;
#pragma unroll
                for (int c = 0; c < int(traits::cell_cfg.channel_count); ++c) {
#pragma unroll
                    for (int y = y0; y < y1; ++y) {
#pragma unroll
                        for (int x = x0; x < x1; ++x) {
                            output[c * pixels + y * cw + x] =
                                source[c * pixels + (y + PY - DY * ch) * cw + (x + PX - DX * cw)];
                        }
                    }
                }
            }
        };
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_DATABASE_INPUT_OUTPUT_COORD_MAP_INGEST_HPP
