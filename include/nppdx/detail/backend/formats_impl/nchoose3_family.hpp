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

#ifndef NPPDX_DETAIL_BACKEND_INGEST_EXGEST_NCHOOSE3_FAMILY_HPP
#define NPPDX_DETAIL_BACKEND_INGEST_EXGEST_NCHOOSE3_FAMILY_HPP

#include <cstdint>
#include <type_traits>
#if defined(__CUDACC__) && (!defined(NPPDX_ENABLE_HALF_INGEST) || (NPPDX_ENABLE_HALF_INGEST != 0))
#    include <cuda_fp16.h>
#endif
#include "nppdx/detail/backend/constants.hpp"
#include "nppdx/detail/backend/formats_impl/format_backend.hpp"
#include "nppdx/detail/backend/formats_impl/clamp_utils.hpp"

// Fast path control (from NPP)
#ifndef USE_FAST_PATH
#    define USE_FAST_PATH 1
#endif

namespace nppdx {
    namespace detail {
        namespace backend {

            // Nchoose3 backend

// nvcc: store_GMEM_12_bytes_aligned uses three st.global.cs.u32 when enabled;
// otherwise three uchar4 writes. Keep both names so the old monolithic-header
// toggle and the split-header RGB24-specific toggle both work.
#ifndef NPPDX_ST_GLOBAL_12_BYTES_PTX
#    ifdef NPPDX_RGB24_ROW_FAST_STORE_PTX
#        define NPPDX_ST_GLOBAL_12_BYTES_PTX NPPDX_RGB24_ROW_FAST_STORE_PTX
#    else
#        define NPPDX_ST_GLOBAL_12_BYTES_PTX 1
#    endif
#endif
#ifndef NPPDX_RGB24_ROW_FAST_STORE_PTX
#    define NPPDX_RGB24_ROW_FAST_STORE_PTX NPPDX_ST_GLOBAL_12_BYTES_PTX
#endif

            // Byte I of w to float without an integer-to-float conversion: placed in the low mantissa bits of 2^23,
            // the byte v gives the float 2^23 + v.
            template<int I>
            __forceinline__ __device__ float u8_to_float(unsigned int w) {
                constexpr unsigned int exponent_bias = 127;
                constexpr unsigned int mantissa_bits = 23;
                // 2^23, the float whose mantissa bits count whole units.
                constexpr float limit_float = float(1u << mantissa_bits);
                // The bit pattern of limit_float; its mantissa bits are all zero.
                constexpr unsigned int limit_uint = (exponent_bias + mantissa_bits) << mantissa_bits;
                // Equivalent to limit_uint | ((w >> (8 * I)) & 0xFFu), in one instruction instead of two or three:
                // byte 0 is byte I of w, bytes 1-3 are those of limit_uint.
                return __uint_as_float(__byte_perm(w, limit_uint, 0x7650 + I)) - limit_float;
            }

            // Swizzle: compile-time component select so vector stays in registers (no pointer/array).
            template<int I>
            __forceinline__ __device__ uint8_t channel_comp(const uchar4& p) {
                if constexpr (I == 0)
                    return p.x;
                else if constexpr (I == 1)
                    return p.y;
                else if constexpr (I == 2)
                    return p.z;
                else
                    return p.w;
            }
            template<int I>
            __forceinline__ __device__ uint16_t channel_comp(const ushort4& p) {
                if constexpr (I == 0)
                    return p.x;
                else if constexpr (I == 1)
                    return p.y;
                else if constexpr (I == 2)
                    return p.z;
                else
                    return p.w;
            }
            // Row loader: one row of CellW pixels (3ch). Specializations for CellW 2|4|6|8 and T uint8_t|uint16_t; else one-pixel-at-a-time.
            template<typename T, int Ch0, int Ch1, int Ch2, unsigned int CellW>
            struct load_Nchoose3_row_impl {
                static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,
                                                            float* ch1, float* ch2) {
                    constexpr size_t pixelBytes = 3 * sizeof(T);
#pragma unroll
                    for (unsigned int col = 0; col < CellW; ++col) {
                        const T* pix          = (const T*)(rowBase + (size_t)col * pixelBytes);
                        ch0[dataOffset + col] = float(pix[Ch0]);
                        ch1[dataOffset + col] = float(pix[Ch1]);
                        ch2[dataOffset + col] = float(pix[Ch2]);
                    }
                }
            };

            // CellW=2 uint8_t: 2 uchar4 (a,b). Direct .x/.y/.z/.w - no comp templates.
#define NPPDX_NCHOOSE3_ROW_IMPL_U8_2(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5)                                      \
    template<>                                                                                                   \
    struct load_Nchoose3_row_impl<uint8_t, Ch0, Ch1, Ch2, 2> {                                                   \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0, \
                                                    float* ch1, float* ch2) {                                    \
            const unsigned int a      = *(const unsigned int*)(rowBase + 0);                                                 \
            const unsigned int b      = *(const unsigned short*)(rowBase + 4);                                                 \
            ch0[dataOffset + 0] = t0;                                                                     \
            ch0[dataOffset + 1] = t1;                                                                     \
            ch1[dataOffset + 0] = t2;                                                                     \
            ch1[dataOffset + 1] = t3;                                                                     \
            ch2[dataOffset + 0] = t4;                                                                     \
            ch2[dataOffset + 1] = t5;                                                                     \
        }                                                                                                        \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(0, 1, 2, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<2>(a), u8_to_float<1>(b))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(0, 2, 1, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<1>(a), u8_to_float<0>(b))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(1, 0, 2, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(a), u8_to_float<1>(b))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(1, 2, 0, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(a), u8_to_float<3>(a))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(2, 0, 1, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<1>(a), u8_to_float<0>(b))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_2(2, 1, 0, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<0>(a), u8_to_float<3>(a))
#undef NPPDX_NCHOOSE3_ROW_IMPL_U8_2
            // CellW=4 uint8_t: 3 uchar4 (a,b,c). Direct .x/.y/.z/.w.
#define NPPDX_NCHOOSE3_ROW_IMPL_U8_4(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11)            \
    template<>                                                                                                   \
    struct load_Nchoose3_row_impl<uint8_t, Ch0, Ch1, Ch2, 4> {                                                   \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0, \
                                                    float* ch1, float* ch2) {                                    \
            const unsigned int a      = *(const unsigned int*)(rowBase + 0);                                                 \
            const unsigned int b      = *(const unsigned int*)(rowBase + 4);                                                 \
            const unsigned int c      = *(const unsigned int*)(rowBase + 8);                                                 \
            ch0[dataOffset + 0] = t0;                                                                     \
            ch0[dataOffset + 1] = t1;                                                                     \
            ch0[dataOffset + 2] = t2;                                                                     \
            ch0[dataOffset + 3] = t3;                                                                     \
            ch1[dataOffset + 0] = t4;                                                                     \
            ch1[dataOffset + 1] = t5;                                                                     \
            ch1[dataOffset + 2] = t6;                                                                     \
            ch1[dataOffset + 3] = t7;                                                                     \
            ch2[dataOffset + 0] = t8;                                                                     \
            ch2[dataOffset + 1] = t9;                                                                     \
            ch2[dataOffset + 2] = t10;                                                                    \
            ch2[dataOffset + 3] = t11;                                                                    \
        }                                                                                                        \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(0, 1, 2, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(0, 2, 1, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(1, 0, 2, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(1, 2, 0, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(2, 0, 1, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_4(2, 1, 0, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c))
#undef NPPDX_NCHOOSE3_ROW_IMPL_U8_4
            // CellW=6 uint8_t: 5 uchar4 (a..e). Direct .x/.y/.z/.w.
#define NPPDX_NCHOOSE3_ROW_IMPL_U8_6(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, \
                                     t15, t16, t17)                                                                  \
    template<>                                                                                                       \
    struct load_Nchoose3_row_impl<uint8_t, Ch0, Ch1, Ch2, 6> {                                                       \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,     \
                                                    float* ch1, float* ch2) {                                        \
            const unsigned int a      = *(const unsigned int*)(rowBase + 0);                                                     \
            const unsigned int b      = *(const unsigned int*)(rowBase + 4);                                                     \
            const unsigned int c      = *(const unsigned int*)(rowBase + 8);                                                     \
            const unsigned int d      = *(const unsigned int*)(rowBase + 12);                                                    \
            const unsigned int e      = *(const unsigned short*)(rowBase + 16);                                                    \
            ch0[dataOffset + 0] = t0;                                                                         \
            ch0[dataOffset + 1] = t1;                                                                         \
            ch0[dataOffset + 2] = t2;                                                                         \
            ch0[dataOffset + 3] = t3;                                                                         \
            ch0[dataOffset + 4] = t4;                                                                         \
            ch0[dataOffset + 5] = t5;                                                                         \
            ch1[dataOffset + 0] = t6;                                                                         \
            ch1[dataOffset + 1] = t7;                                                                         \
            ch1[dataOffset + 2] = t8;                                                                         \
            ch1[dataOffset + 3] = t9;                                                                         \
            ch1[dataOffset + 4] = t10;                                                                        \
            ch1[dataOffset + 5] = t11;                                                                        \
            ch2[dataOffset + 0] = t12;                                                                        \
            ch2[dataOffset + 1] = t13;                                                                        \
            ch2[dataOffset + 2] = t14;                                                                        \
            ch2[dataOffset + 3] = t15;                                                                        \
            ch2[dataOffset + 4] = t16;                                                                        \
            ch2[dataOffset + 5] = t17;                                                                        \
        }                                                                                                            \
    };
            // R at bytes 0,3,6,...,15; G and B at +1 and +2.
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(0, 1, 2, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<2>(a), u8_to_float<1>(b),
                                         u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(0, 2, 1, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<1>(a), u8_to_float<0>(b),
                                         u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(1, 0, 2, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(a), u8_to_float<1>(b),
                                         u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(1, 2, 0, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(a), u8_to_float<3>(a),
                                         u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(2, 0, 1, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<1>(a), u8_to_float<0>(b),
                                         u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_6(2, 1, 0, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<0>(a), u8_to_float<3>(a),
                                         u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d))
#undef NPPDX_NCHOOSE3_ROW_IMPL_U8_6
            // CellW=8 uint8_t: 6 uchar4 (a..f). Direct .x/.y/.z/.w.
#define NPPDX_NCHOOSE3_ROW_IMPL_U8_8(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, \
                                     t15, t16, t17, t18, t19, t20, t21, t22, t23)                                    \
    template<>                                                                                                       \
    struct load_Nchoose3_row_impl<uint8_t, Ch0, Ch1, Ch2, 8> {                                                       \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,     \
                                                    float* ch1, float* ch2) {                                        \
            const unsigned int a      = *(const unsigned int*)(rowBase + 0);                                                     \
            const unsigned int b      = *(const unsigned int*)(rowBase + 4);                                                     \
            const unsigned int c      = *(const unsigned int*)(rowBase + 8);                                                     \
            const unsigned int d      = *(const unsigned int*)(rowBase + 12);                                                    \
            const unsigned int e      = *(const unsigned int*)(rowBase + 16);                                                    \
            const unsigned int f      = *(const unsigned int*)(rowBase + 20);                                                    \
            ch0[dataOffset + 0] = t0;                                                                         \
            ch0[dataOffset + 1] = t1;                                                                         \
            ch0[dataOffset + 2] = t2;                                                                         \
            ch0[dataOffset + 3] = t3;                                                                         \
            ch0[dataOffset + 4] = t4;                                                                         \
            ch0[dataOffset + 5] = t5;                                                                         \
            ch0[dataOffset + 6] = t6;                                                                         \
            ch0[dataOffset + 7] = t7;                                                                         \
            ch1[dataOffset + 0] = t8;                                                                         \
            ch1[dataOffset + 1] = t9;                                                                         \
            ch1[dataOffset + 2] = t10;                                                                        \
            ch1[dataOffset + 3] = t11;                                                                        \
            ch1[dataOffset + 4] = t12;                                                                        \
            ch1[dataOffset + 5] = t13;                                                                        \
            ch1[dataOffset + 6] = t14;                                                                        \
            ch1[dataOffset + 7] = t15;                                                                        \
            ch2[dataOffset + 0] = t16;                                                                        \
            ch2[dataOffset + 1] = t17;                                                                        \
            ch2[dataOffset + 2] = t18;                                                                        \
            ch2[dataOffset + 3] = t19;                                                                        \
            ch2[dataOffset + 4] = t20;                                                                        \
            ch2[dataOffset + 5] = t21;                                                                        \
            ch2[dataOffset + 6] = t22;                                                                        \
            ch2[dataOffset + 7] = t23;                                                                        \
        }                                                                                                            \
    };
            // Six 32-bit loads cover the 24 bytes of 8 pixels.
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(0, 1, 2, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(e), u8_to_float<1>(f), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e),
                                         u8_to_float<3>(e), u8_to_float<2>(f), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(f), u8_to_float<3>(f))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(0, 2, 1, u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(e), u8_to_float<1>(f), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e),
                                         u8_to_float<0>(f), u8_to_float<3>(f), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<3>(e), u8_to_float<2>(f))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(1, 0, 2, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<3>(e), u8_to_float<2>(f), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d),
                                         u8_to_float<2>(e), u8_to_float<1>(f), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(f), u8_to_float<3>(f))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(1, 2, 0, u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<3>(e), u8_to_float<2>(f), u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e),
                                         u8_to_float<0>(f), u8_to_float<3>(f), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(e), u8_to_float<1>(f))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(2, 0, 1, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(f), u8_to_float<3>(f), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d),
                                         u8_to_float<2>(e), u8_to_float<1>(f), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e), u8_to_float<3>(e), u8_to_float<2>(f))
            NPPDX_NCHOOSE3_ROW_IMPL_U8_8(2, 1, 0, u8_to_float<2>(a), u8_to_float<1>(b), u8_to_float<0>(c), u8_to_float<3>(c), u8_to_float<2>(d), u8_to_float<1>(e), u8_to_float<0>(f), u8_to_float<3>(f), u8_to_float<1>(a), u8_to_float<0>(b), u8_to_float<3>(b), u8_to_float<2>(c), u8_to_float<1>(d), u8_to_float<0>(e),
                                         u8_to_float<3>(e), u8_to_float<2>(f), u8_to_float<0>(a), u8_to_float<3>(a), u8_to_float<2>(b), u8_to_float<1>(c), u8_to_float<0>(d), u8_to_float<3>(d), u8_to_float<2>(e), u8_to_float<1>(f))
#undef NPPDX_NCHOOSE3_ROW_IMPL_U8_8

            // CellW=2 uint16_t: 2 ushort4 (a,b). Direct .x/.y/.z/.w.
#define NPPDX_NCHOOSE3_ROW_IMPL_U16_2(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5)                                     \
    template<>                                                                                                   \
    struct load_Nchoose3_row_impl<uint16_t, Ch0, Ch1, Ch2, 2> {                                                  \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0, \
                                                    float* ch1, float* ch2) {                                    \
            const ushort4 a     = *(const ushort4*)(rowBase + 0);                                                \
            const ushort2 b     = *(const ushort2*)(rowBase + 8);                                                \
            ch0[dataOffset + 0] = float(t0);                                                                     \
            ch0[dataOffset + 1] = float(t1);                                                                     \
            ch1[dataOffset + 0] = float(t2);                                                                     \
            ch1[dataOffset + 1] = float(t3);                                                                     \
            ch2[dataOffset + 0] = float(t4);                                                                     \
            ch2[dataOffset + 1] = float(t5);                                                                     \
        }                                                                                                        \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(0, 1, 2, a.x, a.w, a.y, b.x, a.z, b.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(0, 2, 1, a.x, a.w, a.z, b.y, a.y, b.x)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(1, 0, 2, a.y, b.x, a.x, a.w, a.z, b.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(1, 2, 0, a.y, b.x, a.z, b.y, a.x, a.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(2, 0, 1, a.z, b.y, a.x, a.w, a.y, b.x)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_2(2, 1, 0, a.z, b.y, a.y, b.x, a.x, a.w)
#undef NPPDX_NCHOOSE3_ROW_IMPL_U16_2
#define NPPDX_NCHOOSE3_ROW_IMPL_U16_4(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11)           \
    template<>                                                                                                   \
    struct load_Nchoose3_row_impl<uint16_t, Ch0, Ch1, Ch2, 4> {                                                  \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0, \
                                                    float* ch1, float* ch2) {                                    \
            const ushort4 a     = *(const ushort4*)(rowBase + 0);                                                \
            const ushort4 b     = *(const ushort4*)(rowBase + 8);                                                \
            const ushort4 c     = *(const ushort4*)(rowBase + 16);                                               \
            ch0[dataOffset + 0] = float(t0);                                                                     \
            ch0[dataOffset + 1] = float(t1);                                                                     \
            ch0[dataOffset + 2] = float(t2);                                                                     \
            ch0[dataOffset + 3] = float(t3);                                                                     \
            ch1[dataOffset + 0] = float(t4);                                                                     \
            ch1[dataOffset + 1] = float(t5);                                                                     \
            ch1[dataOffset + 2] = float(t6);                                                                     \
            ch1[dataOffset + 3] = float(t7);                                                                     \
            ch2[dataOffset + 0] = float(t8);                                                                     \
            ch2[dataOffset + 1] = float(t9);                                                                     \
            ch2[dataOffset + 2] = float(t10);                                                                    \
            ch2[dataOffset + 3] = float(t11);                                                                    \
        }                                                                                                        \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(0, 1, 2, a.x, a.w, b.z, c.y, a.y, b.x, b.w, c.z, a.z, b.y, c.x, c.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(0, 2, 1, a.x, a.w, b.z, c.y, a.z, b.y, c.x, c.w, a.y, b.x, b.w, c.z)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(1, 0, 2, a.y, b.x, b.w, c.z, a.x, a.w, b.z, c.y, a.z, b.y, c.x, c.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(1, 2, 0, a.y, b.x, b.w, c.z, a.z, b.y, c.x, c.w, a.x, a.w, b.z, c.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(2, 0, 1, a.z, b.y, c.x, c.w, a.x, a.w, b.z, c.y, a.y, b.x, b.w, c.z)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_4(2, 1, 0, a.z, b.y, c.x, c.w, a.y, b.x, b.w, c.z, a.x, a.w, b.z, c.y)
#undef NPPDX_NCHOOSE3_ROW_IMPL_U16_4
#define NPPDX_NCHOOSE3_ROW_IMPL_U16_6(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, \
                                      t15, t16, t17)                                                                  \
    template<>                                                                                                        \
    struct load_Nchoose3_row_impl<uint16_t, Ch0, Ch1, Ch2, 6> {                                                       \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,      \
                                                    float* ch1, float* ch2) {                                         \
            const ushort4 a     = *(const ushort4*)(rowBase + 0);                                                     \
            const ushort4 b     = *(const ushort4*)(rowBase + 8);                                                     \
            const ushort4 c     = *(const ushort4*)(rowBase + 16);                                                    \
            const ushort4 d     = *(const ushort4*)(rowBase + 24);                                                    \
            const ushort2 e     = *(const ushort2*)(rowBase + 32);                                                    \
            ch0[dataOffset + 0] = float(t0);                                                                          \
            ch0[dataOffset + 1] = float(t1);                                                                          \
            ch0[dataOffset + 2] = float(t2);                                                                          \
            ch0[dataOffset + 3] = float(t3);                                                                          \
            ch0[dataOffset + 4] = float(t4);                                                                          \
            ch0[dataOffset + 5] = float(t5);                                                                          \
            ch1[dataOffset + 0] = float(t6);                                                                          \
            ch1[dataOffset + 1] = float(t7);                                                                          \
            ch1[dataOffset + 2] = float(t8);                                                                          \
            ch1[dataOffset + 3] = float(t9);                                                                          \
            ch1[dataOffset + 4] = float(t10);                                                                         \
            ch1[dataOffset + 5] = float(t11);                                                                         \
            ch2[dataOffset + 0] = float(t12);                                                                         \
            ch2[dataOffset + 1] = float(t13);                                                                         \
            ch2[dataOffset + 2] = float(t14);                                                                         \
            ch2[dataOffset + 3] = float(t15);                                                                         \
            ch2[dataOffset + 4] = float(t16);                                                                         \
            ch2[dataOffset + 5] = float(t17);                                                                         \
        }                                                                                                             \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(0, 1, 2, a.x, a.w, b.z, c.y, d.x, d.w, a.y, b.x, b.w, c.z, d.y, e.x, a.z, b.y,
                                          c.x, c.w, d.z, e.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(0, 2, 1, a.x, a.w, b.z, c.y, d.x, d.w, a.z, b.y, c.x, c.w, d.z, e.y, a.y, b.x,
                                          b.w, c.z, d.y, e.x)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(1, 0, 2, a.y, b.x, b.w, c.z, d.y, e.x, a.x, a.w, b.z, c.y, d.x, d.w, a.z, b.y,
                                          c.x, c.w, d.z, e.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(1, 2, 0, a.y, b.x, b.w, c.z, d.y, e.x, a.z, b.y, c.x, c.w, d.z, e.y, a.x, a.w,
                                          b.z, c.y, d.x, d.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(2, 0, 1, a.z, b.y, c.x, c.w, d.z, e.y, a.x, a.w, b.z, c.y, d.x, d.w, a.y, b.x,
                                          b.w, c.z, d.y, e.x)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_6(2, 1, 0, a.z, b.y, c.x, c.w, d.z, e.y, a.y, b.x, b.w, c.z, d.y, e.x, a.x, a.w,
                                          b.z, c.y, d.x, d.w)
#undef NPPDX_NCHOOSE3_ROW_IMPL_U16_6
#define NPPDX_NCHOOSE3_ROW_IMPL_U16_8(Ch0, Ch1, Ch2, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, \
                                      t15, t16, t17, t18, t19, t20, t21, t22, t23)                                    \
    template<>                                                                                                        \
    struct load_Nchoose3_row_impl<uint16_t, Ch0, Ch1, Ch2, 8> {                                                       \
        static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,      \
                                                    float* ch1, float* ch2) {                                         \
            const ushort4 a     = *(const ushort4*)(rowBase + 0);                                                     \
            const ushort4 b     = *(const ushort4*)(rowBase + 8);                                                     \
            const ushort4 c     = *(const ushort4*)(rowBase + 16);                                                    \
            const ushort4 d     = *(const ushort4*)(rowBase + 24);                                                    \
            const ushort4 e     = *(const ushort4*)(rowBase + 32);                                                    \
            const ushort4 f     = *(const ushort4*)(rowBase + 40);                                                    \
            ch0[dataOffset + 0] = float(t0);                                                                          \
            ch0[dataOffset + 1] = float(t1);                                                                          \
            ch0[dataOffset + 2] = float(t2);                                                                          \
            ch0[dataOffset + 3] = float(t3);                                                                          \
            ch0[dataOffset + 4] = float(t4);                                                                          \
            ch0[dataOffset + 5] = float(t5);                                                                          \
            ch0[dataOffset + 6] = float(t6);                                                                          \
            ch0[dataOffset + 7] = float(t7);                                                                          \
            ch1[dataOffset + 0] = float(t8);                                                                          \
            ch1[dataOffset + 1] = float(t9);                                                                          \
            ch1[dataOffset + 2] = float(t10);                                                                         \
            ch1[dataOffset + 3] = float(t11);                                                                         \
            ch1[dataOffset + 4] = float(t12);                                                                         \
            ch1[dataOffset + 5] = float(t13);                                                                         \
            ch1[dataOffset + 6] = float(t14);                                                                         \
            ch1[dataOffset + 7] = float(t15);                                                                         \
            ch2[dataOffset + 0] = float(t16);                                                                         \
            ch2[dataOffset + 1] = float(t17);                                                                         \
            ch2[dataOffset + 2] = float(t18);                                                                         \
            ch2[dataOffset + 3] = float(t19);                                                                         \
            ch2[dataOffset + 4] = float(t20);                                                                         \
            ch2[dataOffset + 5] = float(t21);                                                                         \
            ch2[dataOffset + 6] = float(t22);                                                                         \
            ch2[dataOffset + 7] = float(t23);                                                                         \
        }                                                                                                             \
    };
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(0, 1, 2, a.x, a.w, b.z, c.y, d.x, d.w, e.z, f.y, a.y, b.x, b.w, c.z, d.y, e.x,
                                          e.w, f.z, a.z, b.y, c.x, c.w, d.z, e.y, f.x, f.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(0, 2, 1, a.x, a.w, b.z, c.y, d.x, d.w, e.z, f.y, a.z, b.y, c.x, c.w, d.z, e.y,
                                          f.x, f.w, a.y, b.x, b.w, c.z, d.y, e.x, e.w, f.z)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(1, 0, 2, a.y, b.x, b.w, c.z, d.y, e.x, e.w, f.z, a.x, a.w, b.z, c.y, d.x, d.w,
                                          e.z, f.y, a.z, b.y, c.x, c.w, d.z, e.y, f.x, f.w)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(1, 2, 0, a.y, b.x, b.w, c.z, d.y, e.x, e.w, f.z, a.z, b.y, c.x, c.w, d.z, e.y,
                                          f.x, f.w, a.x, a.w, b.z, c.y, d.x, d.w, e.z, f.y)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(2, 0, 1, a.z, b.y, c.x, c.w, d.z, e.y, f.x, f.w, a.x, a.w, b.z, c.y, d.x, d.w,
                                          e.z, f.y, a.y, b.x, b.w, c.z, d.y, e.x, e.w, f.z)
            NPPDX_NCHOOSE3_ROW_IMPL_U16_8(2, 1, 0, a.z, b.y, c.x, c.w, d.z, e.y, f.x, f.w, a.y, b.x, b.w, c.z, d.y, e.x,
                                          e.w, f.z, a.x, a.w, b.z, c.y, d.x, d.w, e.z, f.y)
#undef NPPDX_NCHOOSE3_ROW_IMPL_U16_8

#if defined(__CUDACC__) && (!defined(NPPDX_ENABLE_HALF_INGEST) || (NPPDX_ENABLE_HALF_INGEST != 0))
            // __half (fp16) RGB: one-pixel-at-a-time, __half2float. No vectorized row path (no half4).
            template<int Ch0, int Ch1, int Ch2, unsigned int CellW>
            struct load_Nchoose3_row_impl<__half, Ch0, Ch1, Ch2, CellW> {
                static __forceinline__ __device__ void call(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,
                                                            float* ch1, float* ch2) {
                    constexpr size_t pixelBytes = 3 * sizeof(__half);
#    pragma unroll
                    for (unsigned int col = 0; col < CellW; ++col) {
                        const __half* pix     = (const __half*)(rowBase + (size_t)col * pixelBytes);
                        ch0[dataOffset + col] = __half2float(pix[Ch0]);
                        ch1[dataOffset + col] = __half2float(pix[Ch1]);
                        ch2[dataOffset + col] = __half2float(pix[Ch2]);
                    }
                }
            };
#endif

            // Clip is uniform across the block, so the paths below take it as a template
            // argument and branch on it once rather than per sample.
            template<bit_depth R, bool Clip, typename T>
            __forceinline__ __device__ T cvt_sample(float v) {
                if constexpr (Clip) {
                    return (T)fclampf<R>(v);
                } else {
                    return (T)v;
                }
            }

            // Reads the three selected channels of one pixel at a byte offset. Aligned
            // false goes byte by byte, so an odd plane or stride works rather than faults.
            template<typename T, int Ch0, int Ch1, int Ch2, bool Aligned>
            __forceinline__ __device__ void load_pixel_3ch(const uint8_t* p, float& a, float& b, float& c) {
                a = float(load_sample_at<T, Aligned>(p + (size_t)Ch0 * sizeof(T)));
                b = float(load_sample_at<T, Aligned>(p + (size_t)Ch1 * sizeof(T)));
                c = float(load_sample_at<T, Aligned>(p + (size_t)Ch2 * sizeof(T)));
            }

            // Writes the three selected channels of one pixel at a byte offset.
            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, bool Clip, bool Aligned>
            __forceinline__ __device__ void store_pixel_3ch(uint8_t* p, float a, float b, float c) {
                store_sample_at<T, Aligned>(p + (size_t)Ch0 * sizeof(T), cvt_sample<R, Clip, T>(a));
                store_sample_at<T, Aligned>(p + (size_t)Ch1 * sizeof(T), cvt_sample<R, Clip, T>(b));
                store_sample_at<T, Aligned>(p + (size_t)Ch2 * sizeof(T), cvt_sample<R, Clip, T>(c));
            }

            // Whether every row (or pixel) of every cell meets the vector alignment of the load below. aligned and
            // unaligned are decided once from the plane base and pitch; unknown tests each row at run time, which
            // is required when cell rows alternate alignment from one cell to the next.
            enum class row_align { unknown, aligned, unaligned };

            // Vector width in bytes used by load_Nchoose3 for this format, or 0 when it loads scalars only.
            template<typename T, int NChannels, unsigned int CellW>
            __forceinline__ __host__ __device__ constexpr size_t nchoose3_vector_bytes() {
                if constexpr (NChannels == 3 && sizeof(T) == 1 &&
                              (CellW == 2 || CellW == 4 || CellW == 6 || CellW == 8)) {
                    return 4;
                } else if constexpr (NChannels == 3 && NPPDX_STD::is_same_v<T, uint16_t> &&
                                     (CellW == 2 || CellW == 4 || CellW == 6 || CellW == 8)) {
                    return 8;
                } else if constexpr (NChannels == 4 && sizeof(T) == 1) {
                    return 4;
                } else if constexpr (NChannels == 4 && NPPDX_STD::is_same_v<T, uint16_t>) {
                    return 8;
                } else {
                    return 0;
                }
            }

            template<row_align RowAlign, bool Aligned, uintptr_t VecBytes>
            __forceinline__ __device__ bool is_vector_aligned(const uint8_t* p) {
                if constexpr (RowAlign == row_align::unknown) {
                    return Aligned && (reinterpret_cast<uintptr_t>(p) & (VecBytes - 1u)) == 0u;
                } else {
                    return RowAlign == row_align::aligned;
                }
            }

            // Four 8-bit samples per pixel: a two-pixel row is one 8-byte load, a four-pixel row
            // one 16-byte load and an eight-pixel row two. The caller checks the row alignment.
            template<int Ch0, int Ch1, int Ch2, unsigned int CellW>
            __forceinline__ __device__ void load_4ch_u8_row(const uint8_t* rowBase, unsigned int dataOffset, float* ch0,
                                                            float* ch1, float* ch2) {
                uint32_t w[CellW];
                if constexpr (CellW == 2) {
                    const uint64_t v = *reinterpret_cast<const uint64_t*>(rowBase);
                    w[0]             = (uint32_t)v;
                    w[1]             = (uint32_t)(v >> 32);
                } else {
#pragma unroll
                    for (unsigned int i = 0; i < CellW / 4; ++i) {
                        const word128 v = reinterpret_cast<const word128*>(rowBase)[i];
                        w[i * 4 + 0]    = v.w[0];
                        w[i * 4 + 1]    = v.w[1];
                        w[i * 4 + 2]    = v.w[2];
                        w[i * 4 + 3]    = v.w[3];
                    }
                }
#pragma unroll
                for (unsigned int col = 0; col < CellW; ++col) {
                    ch0[dataOffset + col] = u8_to_float<Ch0>(w[col]);
                    ch1[dataOffset + col] = u8_to_float<Ch1>(w[col]);
                    ch2[dataOffset + col] = u8_to_float<Ch2>(w[col]);
                }
            }

            // Row-loop + load_Nchoose3_row_impl (template specializations per CellW). Aligned row → row impl; else scalar.
            template<typename T, int Ch0, int Ch1, int Ch2, int NChannels, bool Aligned, row_align RowAlign,
                     typename CellDataType>
            __forceinline__ __device__ void load_Nchoose3(const uint8_t** src, const size_t* stride, CellDataType& cell,
                                                          const uint32_t nCellX, const uint32_t nCellY) {
                float* ch0 = cell.channel_ptr(0);
                float* ch1 = cell.channel_ptr(1);
                float* ch2 = cell.channel_ptr(2);

                constexpr unsigned int cell_width  = CellDataType::cell_width;
                constexpr unsigned int cell_height = CellDataType::cell_height;
                constexpr size_t       pixelBytes  = NChannels * sizeof(T);

                const uint8_t* srcPlane  = src[0];
                const size_t   srcStride = stride[0];
                const size_t   src0 =
                    (size_t)srcPlane + nCellY * cell_height * srcStride + nCellX * cell_width * pixelBytes;

#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    const uint8_t*     rowBase    = (const uint8_t*)(src0 + row * srcStride);
                    const unsigned int dataOffset = row * cell_width;

                    if constexpr (NChannels == 3 && sizeof(T) == 1 &&
                                  (cell_width == 2 || cell_width == 4 || cell_width == 6 || cell_width == 8)) {
                        if (is_vector_aligned<RowAlign, Aligned, 4>(rowBase)) {
                            load_Nchoose3_row_impl<T, Ch0, Ch1, Ch2, cell_width>::call(rowBase, dataOffset, ch0, ch1,
                                                                                       ch2);
                        } else {
#pragma unroll
                            for (unsigned int col = 0; col < cell_width; ++col) {
                                load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(
                                    rowBase + (size_t)col * pixelBytes, ch0[dataOffset + col], ch1[dataOffset + col],
                                    ch2[dataOffset + col]);
                            }
                        }
                    } else if constexpr (NChannels == 3 && NPPDX_STD::is_same_v<T, uint16_t> &&
                                         (cell_width == 2 || cell_width == 4 || cell_width == 6 || cell_width == 8)) {
                        if (is_vector_aligned<RowAlign, Aligned, 8>(rowBase)) {
                            load_Nchoose3_row_impl<T, Ch0, Ch1, Ch2, cell_width>::call(rowBase, dataOffset, ch0, ch1,
                                                                                       ch2);
                        } else {
#pragma unroll
                            for (unsigned int col = 0; col < cell_width; ++col) {
                                load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(
                                    rowBase + (size_t)col * pixelBytes, ch0[dataOffset + col], ch1[dataOffset + col],
                                    ch2[dataOffset + col]);
                            }
                        }
#if defined(__CUDACC__) && (!defined(NPPDX_ENABLE_HALF_INGEST) || (NPPDX_ENABLE_HALF_INGEST != 0))
                    } else if constexpr (NChannels == 3 && std::is_same_v<T, __half>) {
                        load_Nchoose3_row_impl<__half, Ch0, Ch1, Ch2, cell_width>::call(rowBase, dataOffset, ch0, ch1,
                                                                                        ch2);
                    } else {
#else
                    } else {
#endif
                        if constexpr (NChannels == 4 && sizeof(T) == 1 &&
                                      (cell_width == 2 || cell_width == 4 || cell_width == 8)) {
                            constexpr uintptr_t rowAlign = cell_width == 2 ? 8u : 16u;
                            if ((reinterpret_cast<uintptr_t>(rowBase) & (rowAlign - 1u)) == 0u) {
                                load_4ch_u8_row<Ch0, Ch1, Ch2, cell_width>(rowBase, dataOffset, ch0, ch1, ch2);
                                continue;
                            }
                        }
#pragma unroll
                        for (unsigned int col = 0; col < cell_width; ++col) {
                            const size_t pixelOff = (size_t)col * pixelBytes;
                            // uchar4 needs 4-byte and ushort4 needs 8-byte alignment,
                            // neither of which Aligned implies - it only tests sizeof(T).
                            if constexpr (sizeof(T) == 1 && NChannels <= 4 && (NChannels * sizeof(T) % 4 == 0)) {
                                if (is_vector_aligned<RowAlign, Aligned, 4>(rowBase + pixelOff)) {
                                    const uchar4 p        = *(const uchar4*)(rowBase + pixelOff);
                                    ch0[dataOffset + col] = float(channel_comp<Ch0>(p));
                                    ch1[dataOffset + col] = float(channel_comp<Ch1>(p));
                                    ch2[dataOffset + col] = float(channel_comp<Ch2>(p));
                                } else {
                                    load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(rowBase + pixelOff,
                                                                              ch0[dataOffset + col],
                                                                              ch1[dataOffset + col],
                                                                              ch2[dataOffset + col]);
                                }
                            } else if constexpr (NPPDX_STD::is_same_v<T, uint16_t> && NChannels <= 4 &&
                                                 (NChannels * sizeof(T) % 8 == 0)) {
                                if (is_vector_aligned<RowAlign, Aligned, 8>(rowBase + pixelOff)) {
                                    const ushort4 p       = *(const ushort4*)(rowBase + pixelOff);
                                    ch0[dataOffset + col] = float(channel_comp<Ch0>(p));
                                    ch1[dataOffset + col] = float(channel_comp<Ch1>(p));
                                    ch2[dataOffset + col] = float(channel_comp<Ch2>(p));
                                } else {
                                    load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(rowBase + pixelOff,
                                                                              ch0[dataOffset + col],
                                                                              ch1[dataOffset + col],
                                                                              ch2[dataOffset + col]);
                                }
                            } else {
                                load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(rowBase + pixelOff, ch0[dataOffset + col],
                                                                          ch1[dataOffset + col],
                                                                          ch2[dataOffset + col]);
                            }
                        }
                    }
                }
            }

            // One cell, with clip and alignment fixed at compile time. Unaligned
            // instantiation allows an odd row stride to work rather than fault.
            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, int NChannels,
                     bool Clip, bool Aligned, typename CellDataType>
            __forceinline__ __device__ void save_Nchoose3_cell(uint8_t* dst0, const size_t dstStride, float alpha,
                                                               const CellDataType& cell) {
                const float* ch0 = cell.channel_ptr(0);
                const float* ch1 = cell.channel_ptr(1);
                const float* ch2 = cell.channel_ptr(2);

                constexpr unsigned int cell_width  = CellDataType::cell_width;
                constexpr unsigned int cell_height = CellDataType::cell_height;

#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    uint8_t*           rowBase    = dst0 + row * dstStride;
                    const unsigned int dataOffset = row * cell_width;
#pragma unroll
                    for (unsigned int col = 0; col < cell_width; ++col) {
                        uint8_t* pix = rowBase + (size_t)col * NChannels * sizeof(T);
                        store_sample_at<T, Aligned>(pix + Ch0 * sizeof(T),
                                                    cvt_sample<R, Clip, T>(ch0[dataOffset + col]));
                        store_sample_at<T, Aligned>(pix + Ch1 * sizeof(T),
                                                    cvt_sample<R, Clip, T>(ch1[dataOffset + col]));
                        store_sample_at<T, Aligned>(pix + Ch2 * sizeof(T),
                                                    cvt_sample<R, Clip, T>(ch2[dataOffset + col]));
                        if constexpr (AlphaChannel >= 0) {
                            store_sample_at<T, Aligned>(pix + AlphaChannel * sizeof(T),
                                                        cvt_sample<R, Clip, T>(alpha));
                        }
                    }
                }
            }

            // One scalar store per component, correct for any cell shape and any
            // stride. This packs whole machine words instead, which
            // is worth several times this on exgest, but each needs an alignment it has
            // to test for and so needs this to fall back to.
            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, int NChannels,
                     typename CellDataType>
            __forceinline__ __device__ void save_Nchoose3_scalar(uint8_t* dst0, const size_t dstStride,
                                                                 const void* dstPlane, bool clip, float alpha,
                                                                 const CellDataType& cell) {
                const bool aligned = plane_is_T_aligned<T>(dstPlane, dstStride);
                if (clip) {
                    if (aligned) {
                        save_Nchoose3_cell<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, true, true>(
                            dst0, dstStride, alpha, cell);
                    } else {
                        save_Nchoose3_cell<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, true, false>(
                            dst0, dstStride, alpha, cell);
                    }
                } else {
                    if (aligned) {
                        save_Nchoose3_cell<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, false, true>(
                            dst0, dstStride, alpha, cell);
                    } else {
                        save_Nchoose3_cell<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, false, false>(
                            dst0, dstStride, alpha, cell);
                    }
                }
            }

#if NPPDX_ST_GLOBAL_12_BYTES_PTX && defined(__CUDACC__) && defined(__NVCC__)
            // Three st.global.cs.u32 (12 bytes). dst must be 4-byte aligned; w* are pre-packed.
            __forceinline__ __device__ void nppdx_st_global_12_bytes_ptx(uint8_t* dst, uint32_t w0, uint32_t w1,
                                                                         uint32_t w2) {
                uint8_t* const p4 = dst + 4;
                uint8_t* const p8 = dst + 8;
                asm volatile("st.global.cs.u32 [%0], %1;\n\t"
                             "st.global.cs.u32 [%2], %3;\n\t"
                             "st.global.cs.u32 [%4], %5;"
                             :
                             : "l"(dst), "r"(w0), "l"(p4), "r"(w1), "l"(p8), "r"(w2)
                             : "memory");
            }
#endif

#if defined(__CUDACC__) || defined(NPPDX_CLANG_CUDA_COMPAT)
            __forceinline__ __device__ void store_GMEM_12_bytes_aligned(uint8_t* rowBase, const uchar4& a,
                                                                        const uchar4& b, const uchar4& c) {
#    if NPPDX_ST_GLOBAL_12_BYTES_PTX && defined(__NVCC__)
                // uchar4 is 4 bytes x,y,z,w at increasing addresses — same bit pattern as little-endian u32.
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&a);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b);
                const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&c);
                nppdx_st_global_12_bytes_ptx(rowBase, w0, w1, w2);
#    else
                uchar4* const rowB4 = reinterpret_cast<uchar4*>(rowBase);
                rowB4[0]            = a;
                rowB4[1]            = b;
                rowB4[2]            = c;
#    endif
            }
#endif


            // The helpers below stage packed words in a small array before storing them.
            // Every subscript has to stay a compile-time constant, either a literal or an
            // unrolled loop induction variable. A runtime subscript makes the array
            // addressable and it lands in local memory, which is the spill this file was
            // rebuilt to remove.

            // Packs four consecutive rgb24 pixels into three 32-bit words and stores
            // them. 12 bytes is the common unit for this family - four pixels of rgb24
            // or two of rgb16 - so every cell width worth specialising is a whole number
            // of these, and 4-byte alignment is the only precondition.
            template<bool Clip>
            __forceinline__ __device__ void pack_rgb24_4px(const float* ch0, const float* ch1, const float* ch2,
                                                            unsigned int d, uint32_t& w0, uint32_t& w1,
                                                            uint32_t& w2) {
                constexpr bit_depth R = bit_depth::bpp_8u;
#define NPPDX_S(CH, I) ((uint32_t)cvt_sample<R, Clip, unsigned char>(CH[d + (I)]))
                // Bytes run R0 G0 B0 R1 | G1 B1 R2 G2 | B2 R3 G3 B3, and a little-endian
                // word takes its first byte in the low bits.
                w0 = NPPDX_S(ch0, 0) | (NPPDX_S(ch1, 0) << 8) | (NPPDX_S(ch2, 0) << 16) | (NPPDX_S(ch0, 1) << 24);
                w1 = NPPDX_S(ch1, 1) | (NPPDX_S(ch2, 1) << 8) | (NPPDX_S(ch0, 2) << 16) | (NPPDX_S(ch1, 2) << 24);
                w2 = NPPDX_S(ch2, 2) | (NPPDX_S(ch0, 3) << 8) | (NPPDX_S(ch1, 3) << 16) | (NPPDX_S(ch2, 3) << 24);
#undef NPPDX_S
            }

            template<bool Clip>
            __forceinline__ __device__ void store_rgb24_4px_u32(uint8_t* p, const float* ch0, const float* ch1,
                                                             const float* ch2, unsigned int d) {
                uint32_t w0, w1, w2;
                pack_rgb24_4px<Clip>(ch0, ch1, ch2, d, w0, w1, w2);
                store_GMEM_12_bytes_aligned(p, *reinterpret_cast<const uchar4*>(&w0),
                                            *reinterpret_cast<const uchar4*>(&w1),
                                            *reinterpret_cast<const uchar4*>(&w2));
            }

            // Eight rgb24 pixels are 24 bytes, a multiple of 8, so the row can go out as
            // three 64-bit stores instead of six 32-bit ones.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb24_8px_u64(uint8_t* p, const float* ch0, const float* ch1,
                                                                const float* ch2, unsigned int d) {
                uint32_t q[6];
                pack_rgb24_4px<Clip>(ch0, ch1, ch2, d + 0, q[0], q[1], q[2]);
                pack_rgb24_4px<Clip>(ch0, ch1, ch2, d + 4, q[3], q[4], q[5]);
                // uint2 in this namespace is nppdx's own type, not CUDA's, so pair the
                // words by hand rather than reaching for a vector type.
                uint64_t* const o = reinterpret_cast<uint64_t*>(p);
#pragma unroll
                for (unsigned int i = 0; i < 3; ++i) {
                    o[i] = (uint64_t)q[i * 2 + 0] | ((uint64_t)q[i * 2 + 1] << 32);
                }
            }

            // Byte-store fallback for an unaligned plane or stride, for any cell width.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb24_bytes(uint8_t* p, const float* ch0, const float* ch1,
                                                              const float* ch2, unsigned int d,
                                                              unsigned int pixels) {
                constexpr bit_depth R = bit_depth::bpp_8u;
                for (unsigned int i = 0; i < pixels; ++i) {
                    p[i * 3 + 0] = cvt_sample<R, Clip, uint8_t>(ch0[d + i]);
                    p[i * 3 + 1] = cvt_sample<R, Clip, uint8_t>(ch1[d + i]);
                    p[i * 3 + 2] = cvt_sample<R, Clip, uint8_t>(ch2[d + i]);
                }
            }

            // The three store widths an eight-pixel rgb24 row can take, selected by what
            // the plane and stride are aligned to. Clip is fixed by the caller so none of
            // the arms carries a test.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb24_8px_row(uint8_t* p, const float* ch0, const float* ch1,
                                                                const float* ch2, bool aligned8, bool aligned4) {
                if (aligned8) {
                    store_rgb24_8px_u64<Clip>(p, ch0, ch1, ch2, 0);
                } else if (aligned4) {
                    store_rgb24_4px_u32<Clip>(p + 0, ch0, ch1, ch2, 0);
                    store_rgb24_4px_u32<Clip>(p + 12, ch0, ch1, ch2, 4);
                } else {
                    store_rgb24_bytes<Clip>(p, ch0, ch1, ch2, 0, 8);
                }
            }

            // The cell channel a three-channel pixel stores at byte B. The rgb24 packers take
            // their channels in byte order, so this lets every channel order share them.
            template<int B, int Ch0, int Ch1, int Ch2>
            __forceinline__ __device__ const float* channel_at_byte(const float* ch0, const float* ch1,
                                                                    const float* ch2) {
                if constexpr (Ch0 == B) {
                    return ch0;
                } else if constexpr (Ch1 == B) {
                    return ch1;
                } else {
                    return ch2;
                }
            }

            // Four 8-bit samples per pixel, packed into one 32-bit word with the alpha. A row
            // goes out as one 8-byte store at two pixels, one 16-byte store at four and two
            // at eight. The caller checks that the plane and stride allow the store width.
            template<bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, bool Clip, typename CellDataType>
            __forceinline__ __device__ void save_4ch_u8_cell(uint8_t* dst0, const size_t dstStride, float alpha,
                                                             const CellDataType& cell) {
                constexpr unsigned int cell_width  = CellDataType::cell_width;
                constexpr unsigned int cell_height = CellDataType::cell_height;
                const float*           ch0         = cell.channel_ptr(0);
                const float*           ch1         = cell.channel_ptr(1);
                const float*           ch2         = cell.channel_ptr(2);
                const uint32_t         a = (uint32_t)cvt_sample<R, Clip, uint8_t>(alpha) << (8 * AlphaChannel);

#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    uint8_t*           rowBase = dst0 + row * dstStride;
                    const unsigned int d       = row * cell_width;
                    uint32_t           w[cell_width];
#pragma unroll
                    for (unsigned int col = 0; col < cell_width; ++col) {
                        w[col] = a | ((uint32_t)cvt_sample<R, Clip, uint8_t>(ch0[d + col]) << (8 * Ch0)) |
                                 ((uint32_t)cvt_sample<R, Clip, uint8_t>(ch1[d + col]) << (8 * Ch1)) |
                                 ((uint32_t)cvt_sample<R, Clip, uint8_t>(ch2[d + col]) << (8 * Ch2));
                    }
                    if constexpr (cell_width == 2) {
                        *reinterpret_cast<uint64_t*>(rowBase) = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
                    } else {
#pragma unroll
                        for (unsigned int i = 0; i < cell_width / 4; ++i) {
                            word128 v;
                            v.w[0]                                 = w[i * 4 + 0];
                            v.w[1]                                 = w[i * 4 + 1];
                            v.w[2]                                 = w[i * 4 + 2];
                            v.w[3]                                 = w[i * 4 + 3];
                            reinterpret_cast<word128*>(rowBase)[i] = v;
                        }
                    }
                }
            }

            // Three 8-bit samples per pixel, in any channel order. A row goes out as 32-bit words at
            // four pixels and as 64-bit words at eight, each when the plane and stride allow it.
            template<bool Clip, int Ch0, int Ch1, int Ch2, typename CellDataType>
            __forceinline__ __device__ void save_3ch_u8_cell(uint8_t* dst0, const size_t dstStride, bool aligned8,
                                                             bool aligned4, const CellDataType& cell) {
                constexpr unsigned int cell_width  = CellDataType::cell_width;
                constexpr unsigned int cell_height = CellDataType::cell_height;
                static_assert(cell_width == 4 || cell_width == 8, "the row stores write 4 or 8 pixels");
                const float*           c0          = cell.channel_ptr(0);
                const float*           c1          = cell.channel_ptr(1);
                const float*           c2          = cell.channel_ptr(2);
                const float*           b0          = channel_at_byte<0, Ch0, Ch1, Ch2>(c0, c1, c2);
                const float*           b1          = channel_at_byte<1, Ch0, Ch1, Ch2>(c0, c1, c2);
                const float*           b2          = channel_at_byte<2, Ch0, Ch1, Ch2>(c0, c1, c2);

#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    uint8_t*           rowBase = dst0 + row * dstStride;
                    const unsigned int d       = row * cell_width;
                    if constexpr (cell_width == 8) {
                        store_rgb24_8px_row<Clip>(rowBase, b0 + d, b1 + d, b2 + d, aligned8, aligned4);
                    } else if (aligned4) {
                        store_rgb24_4px_u32<Clip>(rowBase, b0, b1, b2, d);
                    } else {
                        store_rgb24_bytes<Clip>(rowBase, b0, b1, b2, d, cell_width);
                    }
                }
            }

            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, int NChannels,
                     typename CellDataType>
            __forceinline__ __device__ void save_Nchoose3(uint8_t** dst, const size_t* stride, bool clip, float alpha,
                                                          const CellDataType& cell, const uint32_t nCellX,
                                                          const uint32_t nCellY) {
                NPPDX_ASSERT_EXGEST_CELL(CellDataType);
                constexpr unsigned int cell_width  = CellDataType::cell_width;
                constexpr unsigned int cell_height = CellDataType::cell_height;
                constexpr size_t       pixelBytes  = NChannels * sizeof(T);

                uint8_t*     dstPlane  = dst[0];
                const size_t dstStride = stride[0];
                uint8_t*     dst0      = dstPlane + nCellY * cell_height * dstStride + nCellX * cell_width * pixelBytes;

                if constexpr (NChannels == 4 && sizeof(T) == 1 && AlphaChannel >= 0 &&
                              (cell_width == 2 || cell_width == 4 || cell_width == 8)) {
                    // The cell base is nCellX * cell_width * 4 bytes, a multiple of the store width.
                    using StoreT = NPPDX_STD::conditional_t<cell_width == 2, uint64_t, word128>;
                    if (plane_is_T_aligned<StoreT>(dstPlane, dstStride)) {
                        if (clip) {
                            save_4ch_u8_cell<R, Ch0, Ch1, Ch2, AlphaChannel, true>(dst0, dstStride, alpha, cell);
                        } else {
                            save_4ch_u8_cell<R, Ch0, Ch1, Ch2, AlphaChannel, false>(dst0, dstStride, alpha, cell);
                        }
                        return;
                    }
                } else if constexpr (NChannels == 3 && sizeof(T) == 1 && AlphaChannel < 0 &&
                                     ((cell_width == 4 && cell_height == 2) || (cell_width == 8 && cell_height == 1))) {
                    // The cell base is nCellX * cell_width * 3 bytes: a multiple of 4 at four
                    // pixels and of 8 at eight.
                    const bool aligned_8 = plane_is_T_aligned<uint64_t>(dstPlane, dstStride);
                    const bool aligned_4 = plane_is_T_aligned<uint32_t>(dstPlane, dstStride);
                    if (clip) {
                        save_3ch_u8_cell<true, Ch0, Ch1, Ch2>(dst0, dstStride, aligned_8, aligned_4, cell);
                    } else {
                        save_3ch_u8_cell<false, Ch0, Ch1, Ch2>(dst0, dstStride, aligned_8, aligned_4, cell);
                    }
                    return;
                }
                save_Nchoose3_scalar<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels>(dst0, dstStride, dstPlane, clip,
                                                                                   alpha, cell);
            }

            // Packs two consecutive rgb16 pixels into three 32-bit words. Two pixels are
            // 12 bytes, the same unit rgb24 uses for four, so every cell width worth
            // specialising is a whole number of these.
            template<bool Clip>
            __forceinline__ __device__ void pack_rgb16_2px(const float* ch0, const float* ch1, const float* ch2,
                                                            unsigned int d, uint32_t& w0, uint32_t& w1,
                                                            uint32_t& w2) {
                constexpr bit_depth R = bit_depth::bpp_16u;
#define NPPDX_S(CH, I) ((uint32_t)cvt_sample<R, Clip, uint16_t>(CH[d + (I)]))
                // Samples run R0 G0 B0 R1 G1 B1, each a little-endian uint16.
                w0 = NPPDX_S(ch0, 0) | (NPPDX_S(ch1, 0) << 16);
                w1 = NPPDX_S(ch2, 0) | (NPPDX_S(ch0, 1) << 16);
                w2 = NPPDX_S(ch1, 1) | (NPPDX_S(ch2, 1) << 16);
#undef NPPDX_S
            }

            // Three 32-bit stores for a two-pixel, 12-byte row.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb16_2px_u32(uint8_t* p, const float* ch0, const float* ch1,
                                                               const float* ch2, unsigned int d) {
                uint32_t w0, w1, w2;
                pack_rgb16_2px<Clip>(ch0, ch1, ch2, d, w0, w1, w2);
                uint32_t* const o = reinterpret_cast<uint32_t*>(p);
                o[0]              = w0;
                o[1]              = w1;
                o[2]              = w2;
            }

            // Three 64-bit stores for a four-pixel, 24-byte row.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb16_4px_u64(uint8_t* p, const float* ch0, const float* ch1,
                                                               const float* ch2, unsigned int d) {
                uint32_t q[6];
                pack_rgb16_2px<Clip>(ch0, ch1, ch2, d + 0, q[0], q[1], q[2]);
                pack_rgb16_2px<Clip>(ch0, ch1, ch2, d + 2, q[3], q[4], q[5]);
                uint64_t* const o = reinterpret_cast<uint64_t*>(p);
#pragma unroll
                for (unsigned int i = 0; i < 3; ++i) {
                    o[i] = (uint64_t)q[i * 2 + 0] | ((uint64_t)q[i * 2 + 1] << 32);
                }
            }

            // Three 128-bit stores for an eight-pixel, 48-byte row.
            template<bool Clip>
            __forceinline__ __device__ void store_rgb16_8px_u128(uint8_t* p, const float* ch0, const float* ch1,
                                                                 const float* ch2, unsigned int d) {
                uint32_t q[12];
#pragma unroll
                for (unsigned int i = 0; i < 4; ++i) {
                    pack_rgb16_2px<Clip>(ch0, ch1, ch2, d + i * 2, q[i * 3 + 0], q[i * 3 + 1], q[i * 3 + 2]);
                }
                word128* const o = reinterpret_cast<word128*>(p);
#pragma unroll
                for (unsigned int i = 0; i < 3; ++i) {
                    word128 v;
                    v.w[0] = q[i * 4 + 0];
                    v.w[1] = q[i * 4 + 1];
                    v.w[2] = q[i * 4 + 2];
                    v.w[3] = q[i * 4 + 3];
                    o[i]   = v;
                }
            }

            // rgb16 specializations. A row is cell_width * 6 bytes, and because the cell
            // base is nCellX * that, the guaranteed alignment follows from cell_width
            // alone: 12 bytes admits a uint32_t store, 24 a uint64_t, 48 a word128.
            // So each shape gets three stores per row instead of six, twelve or
            // twenty-four 16-bit ones. STORET is both the store width and the alignment
            // the plane and stride have to satisfy for that width to be legal.
            //
            // The row loop lives in its own Clip-templated helper so the clip test is
            // resolved once per cell rather than once per row.
#define NPPDX_RGB16_SAVE_SPEC(CELLW, CELLH, ROWBYTES, STORET, STOREFN, CELLTYPE)                            \
    template<bool Clip>                                                                                     \
    __forceinline__ __device__ void STOREFN##_cell(uint8_t* dst0, const size_t dstStride, const float* ch0,  \
                                                   const float* ch1, const float* ch2) {                    \
        _Pragma("unroll") for (unsigned int row = 0; row < (CELLH); ++row) {                                \
            STOREFN<Clip>(dst0 + row * dstStride, ch0, ch1, ch2, row * (CELLW));                            \
        }                                                                                                   \
    }                                                                                                       \
    template<>                                                                                              \
    __forceinline__ __device__ void save_Nchoose3<uint16_t, bit_depth::bpp_16u, 0, 1, 2, -1, 3, CELLTYPE>(   \
        uint8_t** dst, const size_t* stride, bool clip, float alpha, const CELLTYPE& cell,                  \
        const uint32_t nCellX, const uint32_t nCellY) {                                                     \
        const float* ch0       = cell.channel_ptr(0);                                                       \
        const float* ch1       = cell.channel_ptr(1);                                                       \
        const float* ch2       = cell.channel_ptr(2);                                                       \
        uint8_t*     dstPlane  = dst[0];                                                                    \
        const size_t dstStride = stride[0];                                                                 \
        uint8_t*     dst0      = dstPlane + nCellY * (CELLH) * dstStride + nCellX * (ROWBYTES);             \
        if (plane_is_T_aligned<STORET>(dstPlane, dstStride)) {                                              \
            if (clip) {                                                                                     \
                STOREFN##_cell<true>(dst0, dstStride, ch0, ch1, ch2);                                       \
            } else {                                                                                        \
                STOREFN##_cell<false>(dst0, dstStride, ch0, ch1, ch2);                                      \
            }                                                                                               \
        } else {                                                                                            \
            save_Nchoose3_scalar<uint16_t, bit_depth::bpp_16u, 0, 1, 2, -1, 3>(dst0, dstStride, dstPlane,    \
                                                                              clip, alpha, cell);           \
        }                                                                                                   \
    }

            NPPDX_RGB16_SAVE_SPEC(2, 2, 12, uint32_t, store_rgb16_2px_u32, cell_2x2_3ch_const_float)
            NPPDX_RGB16_SAVE_SPEC(4, 2, 24, uint64_t, store_rgb16_4px_u64, cell_4x2_3ch_const_float)
            NPPDX_RGB16_SAVE_SPEC(8, 1, 48, word128, store_rgb16_8px_u128, cell_8x1_3ch_const_float)

#undef NPPDX_RGB16_SAVE_SPEC

            // Safe path: two full-width loops (both unrollable), fetch NChannels when in bounds then replicate halo.
            template<typename T, int Ch0, int Ch1, int Ch2, int NChannels, bool Aligned, row_align RowAlign,
                     typename CellDataType>
            __forceinline__ __device__ void safe_load_Nchoose3_impl(const uint8_t** src, const size_t* stride,
                                                                    CellDataType& cell, const int32_t nCellX,
                                                                    const int32_t nCellY, const int32_t imageWidth,
                                                                    const int32_t imageHeight) {
                constexpr int32_t cell_width  = CellDataType::cell_width;
                constexpr int32_t cell_height = CellDataType::cell_height;

                const int32_t basePixelX = nCellX * cell_width;
                const int32_t basePixelY = nCellY * cell_height;

#if USE_FAST_PATH
                if (basePixelX >= 0 && (basePixelX + cell_width - 1) < imageWidth && basePixelY >= 0 &&
                    (basePixelY + cell_height - 1) < imageHeight) {
                    load_Nchoose3<T, Ch0, Ch1, Ch2, NChannels, Aligned, RowAlign>(src, stride, cell, (uint32_t)nCellX,
                                                                                  (uint32_t)nCellY);
                    return;
                }
#endif

                float*         ch0_data  = cell.channel_ptr(0);
                float*         ch1_data  = cell.channel_ptr(1);
                float*         ch2_data  = cell.channel_ptr(2);
                const uint8_t* srcPlane  = src[0];
                const size_t   srcStride = stride[0];
                // Cell cannot straddle both left and right; fetch only needed edge side
                const bool needLeft = (basePixelX < 0);

#pragma unroll
                for (int32_t row = 0; row < cell_height; ++row) {
                    const int32_t pixelY     = basePixelY + row;
                    const int32_t clampY     = nppdx_max(0, nppdx_min(pixelY, (int32_t)imageHeight - 1));
                    const int32_t dataOffset = row * cell_width;

                    const uint8_t* rowBase = srcPlane + clampY * srcStride;
                    const int32_t  edgeIdx = needLeft ? 0 : (imageWidth - 1) * NChannels;
                    float          e0, e1, e2;
                    load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(rowBase + (size_t)edgeIdx * sizeof(T), e0, e1, e2);

                    // Single loop (full cell width, unrollable): in bounds -> fetch NChannels, else -> replicate edge
#pragma unroll
                    for (int32_t i = 0; i < cell_width; ++i) {
                        const int32_t imgX = basePixelX + i;
                        if (imgX >= 0 && imgX < (int32_t)imageWidth) {
                            const size_t off = (size_t)imgX * NChannels * sizeof(T);
                            load_pixel_3ch<T, Ch0, Ch1, Ch2, Aligned>(rowBase + off, ch0_data[dataOffset + i],
                                                                      ch1_data[dataOffset + i],
                                                                      ch2_data[dataOffset + i]);
                        } else {
                            ch0_data[dataOffset + i] = e0;
                            ch1_data[dataOffset + i] = e1;
                            ch2_data[dataOffset + i] = e2;
                        }
                    }
                }
            }


            template<typename T, int Ch0, int Ch1, int Ch2, int NChannels, typename CellDataType>
            __forceinline__ __device__ void safe_load_Nchoose3(const uint8_t** src, const size_t* stride,
                                                               CellDataType& cell, const int32_t nCellX,
                                                               const int32_t nCellY, const int32_t imageWidth,
                                                               const int32_t imageHeight) {
                constexpr size_t vecBytes = nchoose3_vector_bytes<T, NChannels, CellDataType::cell_width>();
                constexpr size_t cellRowBytes = CellDataType::cell_width * NChannels * sizeof(T);
                if constexpr (vecBytes != 0 && cellRowBytes % vecBytes == 0) {
                    // Every cell starts a whole number of vectors into its row, so the base and pitch decide the
                    // alignment of all rows.
                    const bool planeVecAligned =
                        ((reinterpret_cast<uintptr_t>(src[0]) | stride[0]) & (vecBytes - 1u)) == 0u;
                    if (planeVecAligned) {
                        safe_load_Nchoose3_impl<T, Ch0, Ch1, Ch2, NChannels, true, row_align::aligned>(
                            src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                    } else if (plane_is_T_aligned<T>(src[0], stride[0])) {
                        safe_load_Nchoose3_impl<T, Ch0, Ch1, Ch2, NChannels, true, row_align::unaligned>(
                            src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                    } else {
                        safe_load_Nchoose3_impl<T, Ch0, Ch1, Ch2, NChannels, false, row_align::unaligned>(
                            src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                    }
                } else if (plane_is_T_aligned<T>(src[0], stride[0])) {
                    safe_load_Nchoose3_impl<T, Ch0, Ch1, Ch2, NChannels, true, row_align::unknown>(
                        src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                } else {
                    safe_load_Nchoose3_impl<T, Ch0, Ch1, Ch2, NChannels, false, row_align::unknown>(
                        src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                }
            }

            // Safe path. nCellX/nCellY are signed by design: cells may lie outside the
            // image so ingest can replicate the edge. The word "safe" means we do the
            // right thing: we write only the valid part of the cell, regardless of image shape.
            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, int NChannels, bool Aligned,
                     typename CellDataType>
            __forceinline__ __device__ void safe_save_Nchoose3_impl(uint8_t** dst, const size_t* stride, bool clip,
                                                                    float alpha, const CellDataType& cell,
                                                                    int32_t nCellX, int32_t nCellY,
                                                                    int32_t imageWidth, int32_t imageHeight) {
                constexpr int32_t cell_width  = CellDataType::cell_width;
                constexpr int32_t cell_height = CellDataType::cell_height;

#if USE_FAST_PATH
                if (nCellX >= 0 && nCellX * cell_width + cell_width - 1 < imageWidth && nCellY >= 0 &&
                    nCellY * cell_height + cell_height - 1 < imageHeight) {
                    save_Nchoose3<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels>(dst, stride, clip, alpha, cell,
                                                                                (uint32_t)nCellX, (uint32_t)nCellY);
                    return;
                }
#endif

                const int32_t basePixelX = nCellX * cell_width;
                const int32_t basePixelY = nCellY * cell_height;

                const float* ch0_data = cell.channel_ptr(0);
                const float* ch1_data = cell.channel_ptr(1);
                const float* ch2_data = cell.channel_ptr(2);

                const int32_t validStartX = nppdx_max(0, -basePixelX);
                const int32_t validEndX   = nppdx_min(cell_width, imageWidth - basePixelX);
                const int32_t validStartY = nppdx_max(0, -basePixelY);
                const int32_t validEndY   = nppdx_min(cell_height, imageHeight - basePixelY);
                if (validStartX >= validEndX || validStartY >= validEndY)
                    return;

                constexpr size_t pixelBytes = NChannels * sizeof(T);
                uint8_t*         dstPlane   = dst[0];
                const size_t     dstStride  = stride[0];
                const size_t     dst0 =
                    (size_t)dstPlane + nCellY * cell_height * dstStride + nCellX * cell_width * pixelBytes;

                // Same pattern as safe_load_Nchoose3: T* rowBase per row, off = i*NChannels, direct channel indexing
                if constexpr (AlphaChannel >= 0) {
                    const T alphaValue = clip ? (T)fclampf<R>(alpha) : (T)alpha;
#pragma unroll
                    for (int32_t row = 0; row < cell_height; ++row) {
                        if (row >= validStartY && row < validEndY) {
                            uint8_t*      rowBase    = (uint8_t*)(dst0 + row * dstStride);
                            const int32_t dataOffset = row * cell_width;

                            if (clip) {
#pragma unroll
                                for (int32_t i = 0; i < cell_width; ++i) {
                                    if (i < validEndX) {
                                        uint8_t* px = rowBase + (size_t)i * pixelBytes;
                                        store_pixel_3ch<T, R, Ch0, Ch1, Ch2, true, Aligned>(
                                            px, ch0_data[dataOffset + i], ch1_data[dataOffset + i],
                                            ch2_data[dataOffset + i]);
                                        store_sample_at<T, Aligned>(px + (size_t)AlphaChannel * sizeof(T), alphaValue);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int32_t i = 0; i < cell_width; ++i) {
                                    if (i < validEndX) {
                                        uint8_t* px = rowBase + (size_t)i * pixelBytes;
                                        store_pixel_3ch<T, R, Ch0, Ch1, Ch2, false, Aligned>(
                                            px, ch0_data[dataOffset + i], ch1_data[dataOffset + i],
                                            ch2_data[dataOffset + i]);
                                        store_sample_at<T, Aligned>(px + (size_t)AlphaChannel * sizeof(T), alphaValue);
                                    }
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int32_t row = 0; row < cell_height; ++row) {
                        if (row >= validStartY && row < validEndY) {
                            uint8_t*      rowBase    = (uint8_t*)(dst0 + row * dstStride);
                            const int32_t dataOffset = row * cell_width;

                            if (clip) {
#pragma unroll
                                for (int32_t i = 0; i < cell_width; ++i) {
                                    if (i < validEndX) {
                                        store_pixel_3ch<T, R, Ch0, Ch1, Ch2, true, Aligned>(
                                            rowBase + (size_t)i * pixelBytes, ch0_data[dataOffset + i],
                                            ch1_data[dataOffset + i], ch2_data[dataOffset + i]);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int32_t i = 0; i < cell_width; ++i) {
                                    if (i < validEndX) {
                                        store_pixel_3ch<T, R, Ch0, Ch1, Ch2, false, Aligned>(
                                            rowBase + (size_t)i * pixelBytes, ch0_data[dataOffset + i],
                                            ch1_data[dataOffset + i], ch2_data[dataOffset + i]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            template<typename T, bit_depth R, int Ch0, int Ch1, int Ch2, int AlphaChannel, int NChannels,
                     typename CellDataType>
            __forceinline__ __device__ void safe_save_Nchoose3(uint8_t** dst, const size_t* stride, bool clip,
                                                               float alpha, const CellDataType& cell, int32_t nCellX,
                                                               int32_t nCellY, int32_t imageWidth,
                                                               int32_t imageHeight) {
                NPPDX_ASSERT_EXGEST_CELL(CellDataType);
                if (plane_is_T_aligned<T>(dst[0], stride[0])) {
                    safe_save_Nchoose3_impl<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, true>(
                        dst, stride, clip, alpha, cell, nCellX, nCellY, imageWidth, imageHeight);
                } else {
                    safe_save_Nchoose3_impl<T, R, Ch0, Ch1, Ch2, AlphaChannel, NChannels, false>(
                        dst, stride, clip, alpha, cell, nCellX, nCellY, imageWidth, imageHeight);
                }
            }

            // NChoose3 formats

            template<>
            struct format_backend<packing_format::rgb16> {
                static constexpr bool is_implemented = true;

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_load(const uint8_t** src, const size_t* stride,
                                                                 CellDataType& cell, const int32_t nCellX,
                                                                 const int32_t nCellY, const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    safe_load_Nchoose3<uint16_t, 0, 1, 2, 3>(src, stride, cell, nCellX, nCellY, imageWidth,
                                                             imageHeight);
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_save(uint8_t** dst, const size_t* stride, bool clip,
                                                                 float alpha, const CellDataType& cell,
                                                                 const int32_t nCellX, const int32_t nCellY,
                                                                 const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    safe_save_Nchoose3<uint16_t, bit_depth::bpp_16u, 0, 1, 2, -1, 3>(
                        dst, stride, clip, alpha, cell, nCellX, nCellY, imageWidth, imageHeight);
                }
            };

            // 8-bit formats that differ only in where R, G, B (and alpha, or -1 for none) sit in
            // the pixel, and in the pixel size.
#define NPPDX_NCHOOSE3_U8_BACKEND(FORMAT, R_BYTE, G_BYTE, B_BYTE, A_BYTE, PIXEL_BYTES)                                \
    template<>                                                                                                        \
    struct format_backend<packing_format::FORMAT> {                                                                   \
        static constexpr bool is_implemented = true;                                                                  \
                                                                                                                      \
        template<typename CellDataType>                                                                               \
        __forceinline__ __device__ static void safe_load(const uint8_t** src, const size_t* stride,                   \
                                                         CellDataType& cell, const int32_t nCellX,                    \
                                                         const int32_t nCellY, const uint32_t imageWidth,             \
                                                         const uint32_t imageHeight) {                                \
            safe_load_Nchoose3<uint8_t, R_BYTE, G_BYTE, B_BYTE, PIXEL_BYTES>(src, stride, cell, nCellX, nCellY,       \
                                                                             imageWidth, imageHeight);                \
        }                                                                                                             \
                                                                                                                      \
        template<typename CellDataType>                                                                               \
        __forceinline__ __device__ static void safe_save(uint8_t** dst, const size_t* stride, bool clip, float alpha, \
                                                         const CellDataType& cell, const int32_t nCellX,              \
                                                         const int32_t nCellY, const uint32_t imageWidth,             \
                                                         const uint32_t imageHeight) {                                \
            safe_save_Nchoose3<uint8_t, bit_depth::bpp_8u, R_BYTE, G_BYTE, B_BYTE, A_BYTE, PIXEL_BYTES>(              \
                dst, stride, clip, alpha, cell, nCellX, nCellY, imageWidth, imageHeight);                             \
        }                                                                                                             \
    };

            NPPDX_NCHOOSE3_U8_BACKEND(rgb24, 0, 1, 2, -1, 3)
            NPPDX_NCHOOSE3_U8_BACKEND(bgr24, 2, 1, 0, -1, 3)
            NPPDX_NCHOOSE3_U8_BACKEND(rgba, 0, 1, 2, 3, 4)
            NPPDX_NCHOOSE3_U8_BACKEND(bgra, 2, 1, 0, 3, 4)
            NPPDX_NCHOOSE3_U8_BACKEND(argb, 1, 2, 3, 0, 4)
            NPPDX_NCHOOSE3_U8_BACKEND(abgr, 3, 2, 1, 0, 4)

#undef NPPDX_NCHOOSE3_U8_BACKEND


        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_INGEST_EXGEST_NCHOOSE3_FAMILY_HPP
