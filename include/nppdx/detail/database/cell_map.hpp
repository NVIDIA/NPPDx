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

#ifndef NPPDX_DETAIL_DATABASE_CELL_MAP_HPP
#define NPPDX_DETAIL_DATABASE_CELL_MAP_HPP

#include "nppdx/detail/database/region.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/types.hpp"
#include "nppdx/utils.hpp"

namespace nppdx {
    namespace detail {

        // A crop reads the source only for a region of 1 to 2^29 pixels per axis, so a negative extent cast to
        // uint2 reads nothing. With the region and the source both under 2^29, a region whose origin is past
        // +-2^30 lies wholly outside the source and reads the same edge as one at +-2^30. Saturating there keeps
        // every position the crop computes inside int.
        inline constexpr int crop_extent_limit = 1 << 29;
        inline constexpr int crop_origin_limit = 1 << 30;

        NPPDX_DECL_NCHD bool crop_reads_source(const region& crop, int width, int height) {
            return crop.size.x - 1u < uint(crop_extent_limit) && crop.size.y - 1u < uint(crop_extent_limit) &&
                   width > 0 && height > 0;
        }

        NPPDX_DECL_NCHD int2 saturated_crop_origin(int2 crop_origin) {
            return {clamp_value(crop_origin.x, -crop_origin_limit, crop_origin_limit),
                    clamp_value(crop_origin.y, -crop_origin_limit, crop_origin_limit)};
        }

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_DATABASE_CELL_MAP_HPP
