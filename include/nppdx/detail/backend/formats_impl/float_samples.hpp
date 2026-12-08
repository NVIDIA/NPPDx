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

#ifndef NPPDX_DETAIL_BACKEND_FLOAT_SAMPLES_HPP
#define NPPDX_DETAIL_BACKEND_FLOAT_SAMPLES_HPP

#include "nppdx/detail/config.hpp"
#include "nppdx/utils.hpp"

#include NPPDX_STD_INCLUDE_CSTDINT
#include NPPDX_STD_INCLUDE_TYPE_TRAITS

namespace nppdx {
    namespace detail {
        namespace backend {

            // Conversions between float and IEEE binary16 bit patterns. Inline PTX avoids a dependency on
            // cuda_fp16.h, which the Clang device-only build does not provide. The #else branches only keep host
            // compilation passes well-formed, and stop with an error if they are ever executed.

            __forceinline__ __device__ float f16_bits_to_float(uint16_t bits) {
#if defined(__CUDA_ARCH__)
                float value;
                asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
                return value;
#else
                (void)bits;
                fatal_error("f16_bits_to_float is device-only");
#endif
            }

            // Rounds to nearest even, so values of 65520 and above become infinity.
            __forceinline__ __device__ uint16_t float_to_f16_bits(float value) {
#if defined(__CUDA_ARCH__)
                uint16_t bits;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
                return bits;
#else
                (void)value;
                fatal_error("float_to_f16_bits is device-only");
#endif
            }

            // Stored samples of the normalized bit depth, by storage type: uint16_t holds a binary16 bit pattern,
            // and float needs no conversion.
            template<typename T>
            __forceinline__ __device__ float decode_float_sample(T sample) {
                if constexpr (NPPDX_STD::is_same_v<T, uint16_t>) {
                    return f16_bits_to_float(sample);
                } else {
                    static_assert(NPPDX_STD::is_same_v<T, float>, "Float samples are stored as uint16_t or float");
                    return sample;
                }
            }

            template<typename T>
            __forceinline__ __device__ T encode_float_sample(float value) {
                if constexpr (NPPDX_STD::is_same_v<T, uint16_t>) {
                    return float_to_f16_bits(value);
                } else {
                    static_assert(NPPDX_STD::is_same_v<T, float>, "Float samples are stored as uint16_t or float");
                    return value;
                }
            }

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_FLOAT_SAMPLES_HPP
