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

#ifndef NPPDX_OPERATORS_EXGEST_RESIZE_HPP
#define NPPDX_OPERATORS_EXGEST_RESIZE_HPP

#include "commondx/detail/expressions.hpp"
#include "commondx/traits/detail/is_operator_fd.hpp"
#include "commondx/traits/detail/get_operator_fd.hpp"
#include "nppdx/operators/operator_type.hpp"
#include "nppdx/operators/formats.hpp"
#include "nppdx/operators/function.hpp"
#include "nppdx/operators/input_output.hpp"
#include "nppdx/operators/operation_operator_traits.hpp"
#include "nppdx/detail/config.hpp"
#include "nppdx/detail/database/cell_config.hpp"
#include "nppdx/detail/database/storage_config.hpp"
#include "nppdx/types.hpp"

namespace nppdx {

    // ExgestResize: writes the current tile to its own image, in its own format, resized by J:K. The tile itself is
    // unchanged, so stages after it keep the input coordinate system. Each tile writes the output cell clusters that
    // start inside it (see resize_geometry.hpp), placed from the tile index and J:K alone.
    // It reads the image in the ingest's coordinate system. A compute-stage Resize changes the tile geometry, so the
    // two do not combine: a Resize before an ExgestResize in one pipeline is not supported.
    struct ExgestResizeData {
        packing_format format {};
        ResizeData     resize {};
        uint2          cell_shape; // {0, 0}: the format's cell
    };

    template<packing_format Format, unsigned int J, unsigned int K, interpolation_method Method>
    struct ExgestResize: public commondx::detail::operator_expression {
        static_assert(J >= 1, "J (input samples) must be at least 1");
        static_assert(K >= 1, "K (output samples) must be at least 1");
        static_assert(NPPDX_STD::gcd(J, K) == 1, "J and K must be coprime");

        static constexpr ExgestResizeData value = {Format, {J, K, Method}, {0, 0}};

        using tag_type = input_output_direction_tag<input_output_direction::exgest_resize>;
    };

    // Per-stage override of the output cell, as BlockDim<> overrides the block on one stage.
    template<uint X, uint Y>
    struct CellShape: public UInt2D<X, Y>, public commondx::detail::operator_expression {
        static_assert(X > 0 && Y > 0, "Cell dimensions must be greater than 0");
    };

    namespace detail {
        // A J:1 ExgestResize with a multi-tap filter has too few output cells per tile to keep the block busy, so it
        // resizes into a temp holding its fp32 output tile and stores cells from there.
        NPPDX_DECL_NCFHD bool exgest_resize_has_temp(const ResizeData& val) {
            return val.output_samples == 1 && val.input_samples > 1 && val.method != interpolation_method::nearest;
        }

        // 4:3 radial Lanczos3 gathers one channel with phase-free blocks into a one-plane temp while the cells
        // gather the other two from the role table.
        NPPDX_DECL_NCFHD bool exgest_resize_caches_a_channel(const ResizeData& val) {
            return val.input_samples == 4 && val.output_samples == 3 && val.method == interpolation_method::lanczos3;
        }

        NPPDX_DECL_NCHD cell_config get_cell_config(int sm, const ExgestResizeData& val) {
            cell_config cfg = get_cell_config(sm, val.format);
            if (val.cell_shape.x != 0) {
                cfg.size = val.cell_shape;
            }
            return cfg;
        }
    } // namespace detail

    template<>
    struct operation_operator_traits<input_output_direction_tag<input_output_direction::exgest_resize>> {
        using value_type                        = ExgestResizeData;
        NPPDX_DECL_SC operator_type op_type_val = operator_type::exgest_resize;
        NPPDX_DECL_NSCHD Halo4 get_local_halo(const value_type& val) { return compute_local_halo(val.resize); }
        NPPDX_DECL_NSCHD detail::storage_config get_storage_config(const value_type& val, const layout_props& layout) {
            detail::storage_config config = detail::make_inplace_storage_config(layout);
            const uint                    K    = val.resize.output_samples;
            const uint2                   cell = detail::get_cell_config(0, val).size;
            // The output: the cell clusters that start inside the tile.
            const uint2 out = detail::backend::resize::compute_resize_output_nominal_tile(
                layout.nominal_size, cell, val.resize.input_samples, K);
            if (get_resize_pass_plan(val.resize) == resize_pass_plan::two_pass && cell.x % K == 0) {
                // Separable functions require staging of the vertical partials (odd pitch, every input column), when
                // all cells see the same horizontal phases. At the cost of parallelism, the output runs in bands of
                // rows from top to bottom, a band a multiple of K and of the cell height, so that the staging stays
                // within a quarter more than one tile plane. Bands under 8 rows gather without staging instead.
                const uint pitch  = layout.memory_size().x | 1u;
                const uint step   = lcm(K, cell.y);
                const uint budget = layout.nominal_size.x * layout.nominal_size.y * 5u / 4u;
                uint       band   = out.y;
                while (band > step && pitch * band * detail::storage_num_channels > budget) {
                    band -= step;
                }
                if (band >= 8u || band == out.y) {
                    config.temp = {{pitch, band}, detail::storage_num_channels};
                    return config;
                }
            }
            if (detail::exgest_resize_caches_a_channel(val.resize)) {
                config.temp = {out, 1};
            } else if (detail::exgest_resize_has_temp(val.resize)) {
                config.temp = {out, detail::storage_num_channels};
            }
            return config;
        }
        NPPDX_DECL_NSCHD uint2 get_output_nominal_tile(const value_type&, uint2 input_nominal) { return input_nominal; }
        using default_op = ExgestResize<packing_format::rgb24, 1, 1, interpolation_method::bilinear>;
    };

} // namespace nppdx

namespace commondx::detail {
    template<nppdx::packing_format Format, unsigned int J, unsigned int K, nppdx::interpolation_method Method>
    struct is_operator<nppdx::operator_type, nppdx::operator_type::exgest_resize,
                       nppdx::ExgestResize<Format, J, K, Method>>: NPPDX_STD::true_type {
    };

    template<nppdx::packing_format Format, unsigned int J, unsigned int K, nppdx::interpolation_method Method>
    struct get_operator_type<nppdx::operator_type, nppdx::ExgestResize<Format, J, K, Method>> {
        static constexpr nppdx::operator_type value = nppdx::operator_type::exgest_resize;
    };

    template<unsigned int X, unsigned int Y>
    struct is_operator<nppdx::operator_type, nppdx::operator_type::cell_shape, nppdx::CellShape<X, Y>>:
        NPPDX_STD::true_type {
    };

    template<unsigned int X, unsigned int Y>
    struct get_operator_type<nppdx::operator_type, nppdx::CellShape<X, Y>> {
        static constexpr nppdx::operator_type value = nppdx::operator_type::cell_shape;
    };
} // namespace commondx::detail

#endif // NPPDX_OPERATORS_EXGEST_RESIZE_HPP
