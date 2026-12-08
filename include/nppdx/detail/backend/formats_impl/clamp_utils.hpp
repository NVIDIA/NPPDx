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

#ifndef NPPDX_DETAIL_BACKEND_INGEST_CLAMP_UTILS_HPP
#define NPPDX_DETAIL_BACKEND_INGEST_CLAMP_UTILS_HPP

#include "nppdx/operators/function.hpp"
#include "nppdx/detail/backend/constants.hpp"

namespace nppdx {
    namespace detail {
        namespace backend {

            // Clamps a value to the range of its bit depth before it is stored. Integer depths (up to 16 bits) also
            // add 0.5, so the truncating conversion that follows rounds to nearest. The normalized depth has no
            // offset: the conversion to half precision rounds to nearest, and single precision is stored as is.
            template<bit_depth Depth>
            __forceinline__ __device__ float fclampf(const float value) {
                constexpr auto bits = NPPDX_STD::int32_t(Depth);
                static_assert(Depth == bit_depth::normalized || (bits > 0 && bits <= 16), "Unsupported bit depth");
                if constexpr (Depth == bit_depth::normalized) {
                    return fminf(fmaxf(value, 0.0f), 1.0f);
                } else {
                    return fminf(fmaxf(value + 0.5f, 0.0f), float((1 << bits) - 1));
                }
            }

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_INGEST_CLAMP_UTILS_HPP
