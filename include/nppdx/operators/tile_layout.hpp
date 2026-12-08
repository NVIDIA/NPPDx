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

#ifndef NPPDX_OPERATORS_TILE_LAYOUT_HPP
#define NPPDX_OPERATORS_TILE_LAYOUT_HPP

#include "commondx/detail/expressions.hpp"
#include "commondx/traits/detail/is_operator_fd.hpp"
#include "commondx/traits/detail/get_operator_fd.hpp"
#include "nppdx/operators/halo.hpp"
#include "nppdx/operators/operator_type.hpp"
#include "nppdx/operators/tile_size.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/types.hpp"

namespace nppdx {

    NPPDX_DECL_NCFHD bool halo_contains(const Halo4& outer, const Halo4& inner) {
        return all(outer.left_top >= inner.left_top) && all(outer.right_bottom >= inner.right_bottom);
    }

    // Image position of tile idx's first pixel, per axis ceil(idx * stride / step) * cell_cluster. A step of 0 means
    // the tile's own nominal size. A resized tile starts at the first resize cell cluster inside its source tile
    // (stride source pixels, step per cluster), so tile origins need not be evenly spaced.
    struct tile_origin_props {
        uint2 stride;
        uint2 step;
        uint2 cell_cluster;
    };

    struct layout_props {
        uint2             nominal_size;
        Halo4             memory_halo;
        Halo4             cumulative_halo;
        tile_origin_props origin = {};

        NPPDX_DECL_NCHD uint2 memory_size() const { return nominal_size + uint2(memory_halo.total()); }

        NPPDX_DECL_NCHD uint2 extended_size() const { return uint2(int2(nominal_size) + cumulative_halo.total()); }

        NPPDX_DECL_NCHD Halo4 padding_halo() const { return memory_halo - cumulative_halo; }

        NPPDX_DECL_NCHD int2 tile_origin(int2 idx) const {
            if (origin.step.x == 0) {
                return idx * int2(nominal_size);
            }
            const int2 step = int2(origin.step);
            return (idx * int2(origin.stride) + step - int2 {1, 1}) / step * int2(origin.cell_cluster);
        }
    };

    // Pipeline-managed: set by the composer on the exgest stages after a resize.
    template<typename StrideT, typename StepT, typename CellClusterT>
    struct TileOrigin: public commondx::detail::operator_expression {
        static_assert(IsUInt2D<StrideT> && IsUInt2D<StepT> && IsUInt2D<CellClusterT>);

        NPPDX_DECL_SC tile_origin_props value = {StrideT::value, StepT::value, CellClusterT::value};
    };

    using DefaultTileOrigin = TileOrigin<UInt2D<0, 0>, UInt2D<0, 0>, UInt2D<0, 0>>;

    template<typename T>
    NPPDX_DECL_CI bool IsTileOrigin = false;
    template<typename StrideT, typename StepT, typename CellClusterT>
    NPPDX_DECL_CI bool IsTileOrigin<TileOrigin<StrideT, StepT, CellClusterT>> = true;

#define NPPDX_MAKE_TILE_ORIGIN(OriginProps)                                                      \
    ::nppdx::TileOrigin<NPPDX_MAKE_UINT2D((OriginProps).stride), NPPDX_MAKE_UINT2D((OriginProps).step), \
                        NPPDX_MAKE_UINT2D((OriginProps).cell_cluster)>

    template<typename NominalTileSizeT, typename MemoryHaloT = EmptyMemoryHalo,
             typename CumulativeHaloT = EmptyCumulativeHalo, typename TileOriginT = DefaultTileOrigin>
    struct TileLayout {
        static_assert(IsUInt2D<NominalTileSizeT>);
        static_assert(IsMemoryHalo<MemoryHaloT>);
        static_assert(IsCumulativeHalo<CumulativeHaloT>);
        static_assert(IsTileOrigin<TileOriginT>);
        static_assert(halo_contains(MemoryHaloT::value, CumulativeHaloT::value),
                      "MemoryHalo must contain CumulativeHalo component by component");

        NPPDX_DECL_SC layout_props value = {NominalTileSizeT::value, MemoryHaloT::value, CumulativeHaloT::value,
                                            TileOriginT::value};

        using NominalTileSize = NominalTileSizeT;
        using MemoryHalo      = MemoryHaloT;
        using CumulativeHalo  = CumulativeHaloT;
    };

    template<typename T>
    NPPDX_DECL_CI bool IsTileLayout = false;
    template<typename NominalTileSizeT, typename MemoryHaloT, typename CumulativeHaloT, typename TileOriginT>
    NPPDX_DECL_CI bool IsTileLayout<TileLayout<NominalTileSizeT, MemoryHaloT, CumulativeHaloT, TileOriginT>> = true;

#define NPPDX_MAKE_LAYOUT(LayoutProps)                                          \
    ::nppdx::TileLayout<NPPDX_MAKE_UINT2D((LayoutProps).nominal_size),          \
                        NPPDX_MAKE_HALO(MemoryHalo, (LayoutProps).memory_halo), \
                        NPPDX_MAKE_HALO(CumulativeHalo, (LayoutProps).cumulative_halo), \
                        NPPDX_MAKE_TILE_ORIGIN((LayoutProps).origin)>

} // namespace nppdx

namespace commondx::detail {
    template<typename StrideT, typename StepT, typename UnitT>
    struct is_operator<nppdx::operator_type, nppdx::operator_type::tile_origin,
                       nppdx::TileOrigin<StrideT, StepT, UnitT>>: NPPDX_STD::true_type {
    };

    template<typename StrideT, typename StepT, typename UnitT>
    struct get_operator_type<nppdx::operator_type, nppdx::TileOrigin<StrideT, StepT, UnitT>> {
        static constexpr nppdx::operator_type value = nppdx::operator_type::tile_origin;
    };
} // namespace commondx::detail

#endif // NPPDX_OPERATORS_TILE_LAYOUT_HPP
