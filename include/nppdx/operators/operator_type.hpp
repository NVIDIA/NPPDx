/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NPPDX_OPERATORS_OPERATOR_TYPE_HPP
#define NPPDX_OPERATORS_OPERATOR_TYPE_HPP

namespace nppdx {
    enum class operator_type
    {
        // Core execution operators (from commondx)
        sm,
        type,
        block,
        block_dim,
        // NPPDx specific operators - minimal set
        input_output,
        ingest,
        input_format = ingest,
        output_format,
        exgest_resize,
        cell_shape,
        // NPPDx image processing functions
        tile_size,
        memory_halo,
        cumulative_halo,
        tile_origin,
        function,
        color_convert,
        color_remap,
        gamma_transform,
        box_blur,
        gaussian_blur,
        median,
        sharpen,
        resize,
        affine_channel_map
    };
} // namespace nppdx

#endif // NPPDX_OPERATORS_OPERATOR_TYPE_HPP
