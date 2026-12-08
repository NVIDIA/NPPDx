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

#ifndef NPPDX_DETAIL_BACKEND_INGEST_EXGEST_FORMAT_BACKEND_HPP
#define NPPDX_DETAIL_BACKEND_INGEST_EXGEST_FORMAT_BACKEND_HPP

#include <cstddef>
#include <cstdint>
#include "nppdx/operators/formats.hpp"
#include "nppdx/detail/database/cell_data.hpp"

#include NPPDX_STD_INCLUDE_TYPE_TRAITS

namespace nppdx {
    namespace detail {
        namespace backend {

            template<packing_format Format>
            struct format_backend {
                static constexpr bool is_implemented = false;
            };

            template<>
            struct format_backend<packing_format::none> {
                static constexpr bool is_implemented = false;
            };

            template<>
            struct format_backend<packing_format::internal> {
                static constexpr bool is_implemented = false;
            };

            // Widest store the hardware offers. Any backend whose row is a multiple of
            // 16 bytes wants this; rgb16 at <8,1> and rgb10 at a 4-divisible cell width
            // both do, so it lives here rather than being redefined per format.
            struct alignas(16) word128 {
                uint32_t w[4];
            };

            // Reads and writes one sample at a byte offset. An odd row stride leaves
            // every multi-byte access in the generic path misaligned, and that faults
            // outright rather than degrading, so the unaligned instantiation goes byte
            // by byte. Aligned is a template argument, so neither path carries a test
            // and the aligned case is what it always was.
            template<typename T, bool Aligned>
            __forceinline__ __device__ void store_sample_at(uint8_t* p, T v) {
                if constexpr (Aligned || sizeof(T) == 1) {
                    *reinterpret_cast<T*>(p) = v;
                } else {
                    const uint8_t* s = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
                    for (unsigned int i = 0; i < sizeof(T); ++i) {
                        p[i] = s[i];
                    }
                }
            }

            template<typename T, bool Aligned>
            __forceinline__ __device__ T load_sample_at(const uint8_t* p) {
                if constexpr (Aligned || sizeof(T) == 1) {
                    return *reinterpret_cast<const T*>(p);
                } else {
                    T        v {};
                    uint8_t* d = reinterpret_cast<uint8_t*>(&v);
#pragma unroll
                    for (unsigned int i = 0; i < sizeof(T); ++i) {
                        d[i] = p[i];
                    }
                    return v;
                }
            }

            // Every backend here addresses a sample as the plane base, plus whole rows
            // of stride, plus a whole multiple of sizeof(T). So the plane pointer and
            // the stride are the only two things that can break alignment, and testing
            // them once per cell decides it for every access in that cell.
            template<typename T>
            __forceinline__ __device__ bool plane_is_T_aligned(const void* plane, size_t stride) {
                if constexpr (sizeof(T) == 1) {
                    return true;
                } else {
                    return (reinterpret_cast<uintptr_t>(plane) % sizeof(T)) == 0u && (stride % sizeof(T)) == 0u;
                }
            }

            using cell_4x2_3ch_float = NPPCellData<CellConfig<UInt2D<4, 2>, 3>, float>;
            using cell_4x2_3ch_const_float = NPPCellData<CellConfig<UInt2D<4, 2>, 3>, const float>;

            // A one-row, eight-wide cell gives each thread a contiguous span that is a
            // multiple of 4 bytes in every packed format here, which is what the wide
            // store paths need. Shared by several backends, so it lives alongside 4x2.
            using cell_8x1_3ch_float = NPPCellData<CellConfig<UInt2D<8, 1>, 3>, float>;
            using cell_8x1_3ch_const_float = NPPCellData<CellConfig<UInt2D<8, 1>, 3>, const float>;

            using cell_2x2_3ch_float = NPPCellData<CellConfig<UInt2D<2, 2>, 3>, float>;
            using cell_2x2_3ch_const_float = NPPCellData<CellConfig<UInt2D<2, 2>, 3>, const float>;

            // Exgest cells are const: process_gmem_cell builds RegsT as add_const_t<U>
            // whenever Ingest is false, so every save sees a const cell. The save paths
            // are function templates with explicit specializations per cell shape, and a
            // non-const cell does not fail to match - it silently selects the generic
            // primary instead of the shape's wide-store specialization, which is a
            // throughput loss with no diagnostic. Asserting here turns that into a
            // compile error. Loads are deliberately not covered: they write the cell.
            template<typename CellDataType>
            NPPDX_DECL_CI bool is_exgest_cell = NPPDX_STD::is_const_v<typename CellDataType::value_type>;

#define NPPDX_ASSERT_EXGEST_CELL(CELLTYPE)                                   \
    static_assert(::nppdx::detail::backend::is_exgest_cell<CELLTYPE>,        \
                  "Exgest cells must be const; a non-const cell would fall " \
                  "back to the generic save path without a diagnostic")

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_INGEST_EXGEST_FORMAT_BACKEND_HPP