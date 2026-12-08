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

#ifndef NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_OPERATIONS_HPP
#define NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_OPERATIONS_HPP

#include "nppdx/operators/color_space.hpp"
#include "nppdx/operators/function.hpp"
#include "nppdx/detail/backend/constants.hpp"
#include "nppdx/detail/database/cell_data.hpp"
#include "nppdx/utils/matrix.hpp"
#include "nppdx/utils/macros.hpp"
#include "nppdx/detail/backend/color_conversion_matrices.hpp"

namespace nppdx {
    namespace detail {
        namespace backend {

            // "Reference" = the fixed numeric convention encoded by scale_* symbols in constants.hpp
            // Both overloads are constexpr: no-arg returns the factor only;
            // float overload multiplies a sample (identical math to factor * x for 8/10/16).
            template<bit_depth InputDepth>
            __forceinline__ __host__ __device__ constexpr float scale_to_reference(float value) {
                if constexpr (InputDepth == bit_depth::bpp_8u) {
                    return value * scale_8bit_to_10bit;
                } else if constexpr (InputDepth == bit_depth::bpp_10u) {
                    return value;
                } else if constexpr (InputDepth == bit_depth::bpp_16u) {
                    return value * scale_16bit_to_10bit;
                } else {
                    static_assert(InputDepth != bit_depth::normalized, "The normalized depth has no 10-bit reference");
                    return value;
                }
            }

            template<bit_depth Depth>
            __forceinline__ __host__ __device__ constexpr float scale_to_reference() {
                if constexpr (Depth == bit_depth::bpp_8u) {
                    return scale_8bit_to_10bit;
                } else if constexpr (Depth == bit_depth::bpp_10u) {
                    return 1.0f;
                } else if constexpr (Depth == bit_depth::bpp_16u) {
                    return scale_16bit_to_10bit;
                } else {
                    static_assert(Depth != bit_depth::normalized, "The normalized depth has no 10-bit reference");
                    return 1.0f;
                }
            }

            template<bit_depth OutputDepth>
            __forceinline__ __host__ __device__ constexpr float scale_from_reference(float value) {
                if constexpr (OutputDepth == bit_depth::bpp_8u) {
                    return value * scale_10bit_to_8bit;
                } else if constexpr (OutputDepth == bit_depth::bpp_10u) {
                    return value;
                } else if constexpr (OutputDepth == bit_depth::bpp_16u) {
                    return value * scale_10bit_to_16bit;
                } else {
                    static_assert(OutputDepth != bit_depth::normalized, "The normalized depth has no 10-bit reference");
                    return value;
                }
            }

            template<bit_depth Depth>
            __forceinline__ __host__ __device__ constexpr float scale_from_reference() {
                if constexpr (Depth == bit_depth::bpp_8u) {
                    return scale_10bit_to_8bit;
                } else if constexpr (Depth == bit_depth::bpp_10u) {
                    return 1.0f;
                } else if constexpr (Depth == bit_depth::bpp_16u) {
                    return scale_10bit_to_16bit;
                } else {
                    static_assert(Depth != bit_depth::normalized, "The normalized depth has no 10-bit reference");
                    return 1.0f;
                }
            }

            // Gray-axis midpoint in coded float space for this bit depth (U/V bias for YUV paths).
            template<bit_depth Depth>
            struct midpoint_gray;

            template<>
            struct midpoint_gray<bit_depth::normalized> {
                static constexpr float value = 0.5f;
            };

            template<>
            struct midpoint_gray<bit_depth::bpp_8u> {
                static constexpr float value = 128.0f;
            };
            template<>
            struct midpoint_gray<bit_depth::bpp_10u> {
                static constexpr float value = uv_offset_10bit; // 512.0f
            };
            template<>
            struct midpoint_gray<bit_depth::bpp_16u> {
                static constexpr float value = 32768.0f;
            };

            // Full-range white in coded float space for this bit depth.
            template<bit_depth Depth>
            __forceinline__ __host__ __device__ constexpr float full_range_white() {
                if constexpr (Depth == bit_depth::bpp_8u) {
                    return scale_zerone_to_8bit;
                } else if constexpr (Depth == bit_depth::bpp_10u) {
                    return scale_zerone_to_10bit;
                } else if constexpr (Depth == bit_depth::bpp_16u) {
                    return scale_zerone_to_16bit;
                } else {
                    static_assert(Depth == bit_depth::normalized, "Unknown bit depth.");
                    return 1.0f;
                }
            }

            // Native depth → native depth linear rescale (one constexpr multiply) that maps full-range white to
            // white. Integer depths go through the 10-bit reference. The normalized depth holds 1.0 for white, the same
            // normalization GammaTransform uses.
            template<bit_depth InputDepth, bit_depth OutputDepth>
            __forceinline__ __host__ __device__ constexpr float scale_depth() {
                if constexpr (InputDepth == bit_depth::normalized || OutputDepth == bit_depth::normalized) {
                    return full_range_white<OutputDepth>() / full_range_white<InputDepth>();
                } else {
                    return scale_to_reference<InputDepth>() * scale_from_reference<OutputDepth>();
                }
            }

            namespace color_conversion {

                template<bit_depth InD, bit_depth OutD, color_space CS>
                __forceinline__ __device__ void yuv_to_rgb_scale_cell(float y, float u, float v, float& r, float& g,
                                                                      float& b) {
                    constexpr float S  = scale_depth<InD, OutD>();
                    constexpr float m  = midpoint_gray<InD>::value;
                    const float     du = u - m;
                    const float     dv = v - m;

                    constexpr matrix<float, 3, 3> coefs = select_yuv_to_rgb_matrix<float>(CS);

                    r = S * (y + coefs[0][2] * dv);
                    g = S * (y + coefs[1][1] * du + coefs[1][2] * dv);
                    b = S * (y + coefs[2][1] * du);
                }

                template<bit_depth InD, bit_depth OutD, color_space CS>
                __forceinline__ __device__ void rgb_to_yuv_scale_cell(float r, float g, float b, float& y, float& u,
                                                                      float& v) {
                    constexpr float S      = scale_depth<InD, OutD>();
                    constexpr float uv_add = midpoint_gray<OutD>::value;

                    constexpr matrix<float, 3, 3> coefs = select_rgb_to_yuv_matrix<float>(CS);

                    y = S * (coefs[0][0] * r + coefs[0][1] * g + coefs[0][2] * b);
                    u = S * (coefs[1][0] * r + coefs[1][1] * g + coefs[1][2] * b) + uv_add;
                    v = S * (coefs[2][0] * r + coefs[2][1] * g + coefs[2][2] * b) + uv_add;
                }

                // Generic conversion function using explicit dispatch with bit depth scaling
                template<bit_depth InputBitDepth, bit_depth OutputBitDepth, color_space InputColorSpace,
                         color_space OutputColorSpace, typename CellCfg, typename T>
                __forceinline__ __device__ void convert(NPPCellData<CellCfg, T> npp_cell_data) {
                    static_assert(CellCfg::value.channel_count == 3, "Color conversion requires 3 channels");

                    // Note: color_conversion_supported in nppdx/operators/color_space.hpp must match the
                    // combinations handled by convert<> (and the scale_cell helpers) in this file.
                    static_assert(color_conversion_supported(InputColorSpace, OutputColorSpace),
                                  "Unsupported color space conversion");

                    [[maybe_unused]] static constexpr unsigned int CellPixels = CellCfg::value.cell_pixels();

                    float* c0 = npp_cell_data.channel_ptr(0);
                    float* c1 = npp_cell_data.channel_ptr(1);
                    float* c2 = npp_cell_data.channel_ptr(2);

#pragma unroll
                    for (unsigned int i = 0; i < CellPixels; ++i) {
                        float a = c0[i];
                        float b = c1[i];
                        float c = c2[i];

                        if constexpr (InputColorSpace == OutputColorSpace) {
                            if constexpr (InputBitDepth == OutputBitDepth) {
                                // no-op
                            }
                            else if constexpr (InputColorSpace == color_space::yuv_bt601 ||
                                               InputColorSpace == color_space::yuv_bt709 ||
                                               InputColorSpace == color_space::yuv_bt2020) {
                                constexpr float depth_scale = scale_depth<InputBitDepth, OutputBitDepth>();
                                a *= depth_scale;
                                b = (b - midpoint_gray<InputBitDepth>::value) * depth_scale + midpoint_gray<OutputBitDepth>::value;
                                c = (c - midpoint_gray<InputBitDepth>::value) * depth_scale + midpoint_gray<OutputBitDepth>::value;
                            } else {
                                constexpr float depth_scale = scale_depth<InputBitDepth, OutputBitDepth>();
                                a *= depth_scale;
                                b *= depth_scale;
                                c *= depth_scale;
                            }
                        } else if constexpr (InputColorSpace == color_space::yuv_bt601 &&
                                             OutputColorSpace == color_space::rgb) {
                            yuv_to_rgb_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt601>(a, b, c, a, b,
                                                                                                         c);
                        } else if constexpr (InputColorSpace == color_space::yuv_bt709 &&
                                             OutputColorSpace == color_space::rgb) {
                            yuv_to_rgb_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt709>(a, b, c, a, b,
                                                                                                         c);
                        } else if constexpr (InputColorSpace == color_space::yuv_bt2020 &&
                                             OutputColorSpace == color_space::rgb) {
                            yuv_to_rgb_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt2020>(a, b, c, a, b,
                                                                                                          c);
                        } else if constexpr (InputColorSpace == color_space::rgb &&
                                             OutputColorSpace == color_space::yuv_bt601) {
                            rgb_to_yuv_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt601>(a, b, c, a, b,
                                                                                                         c);
                        } else if constexpr (InputColorSpace == color_space::rgb &&
                                             OutputColorSpace == color_space::yuv_bt709) {
                            rgb_to_yuv_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt709>(a, b, c, a, b,
                                                                                                         c);
                        } else if constexpr (InputColorSpace == color_space::rgb &&
                                             OutputColorSpace == color_space::yuv_bt2020) {
                            rgb_to_yuv_scale_cell<InputBitDepth, OutputBitDepth, color_space::yuv_bt2020>(a, b, c, a, b,
                                                                                                          c);
                        }

                        c0[i] = a;
                        c1[i] = b;
                        c2[i] = c;
                    }

                } // convert

                // RGB to Grayscale conversion (3 channels)
                template<typename CellSize, class T>
                __forceinline__ __device__ void rgb_to_gray(NPPCellData<CellConfig<CellSize, 3>, T>& npp_cell_data) {
                    static constexpr unsigned int CellPixels = CellSize::value.x * CellSize::value.y;
#pragma unroll
                    for (int i = 0; i < CellPixels; ++i) {
                        float gray = 0.299f * npp_cell_data.channel_ptr(0)[i] +
                                     0.587f * npp_cell_data.channel_ptr(1)[i] +
                                     0.114f * npp_cell_data.channel_ptr(2)[i];
                        npp_cell_data.channel_ptr(0)[i] = gray; // R = gray
                        npp_cell_data.channel_ptr(1)[i] = gray; // G = gray
                        npp_cell_data.channel_ptr(2)[i] = gray; // B = gray
                        // ch3 (alpha) is not used in 3-channel processing
                    }
                }

                // Full-range white: 2^n - 1 at an n-bit integer depth, 1.0 at the normalized depth.
                NPPDX_DECL_NCFHD double scale_to_full_f(bit_depth depth) {
                    return depth == bit_depth::normalized ? 1.0
                                                          : double((NPPDX_STD::uint64_t(1) << int32_t(depth)) - 1);
                }

                NPPDX_DECL_NCFHD double scale_from_full_f(bit_depth depth) {
                    return 1.0 / scale_to_full_f(depth);
                }

                // Chroma midpoint: 2^(n-1) at an n-bit integer depth, 0.5 at the normalized depth. A function, since
                // MSVC warns about a constant negative shift (C4293) even in a branch that isn't taken.
                NPPDX_DECL_NCFHD float chroma_offset_f(bit_depth depth) {
                    return depth == bit_depth::normalized ? 0.5f
                                                          : float(NPPDX_STD::uint64_t(1) << (int32_t(depth) - 1));
                }

                // Limited range constants.
                // These correspond to the luma/chroma scale and offset values at 8-bit depth and must be multiplied by
                // limited_base_scale_f(depth) for generic bit-depths.
                NPPDX_DECL_CI double luma_limited_span_factor = double(219);
                NPPDX_DECL_CI double luma_limited_offset_factor = double(16);
                NPPDX_DECL_CI double chroma_limited_span_factor = double(224);
                NPPDX_DECL_CI double chroma_limited_offset_factor = double(128);

                NPPDX_DECL_NCFHD double limited_base_scale_f(bit_depth depth) {
                    return double(NPPDX_STD::uint64_t(1) << (int32_t(depth) - 8));
                }

                NPPDX_DECL_NCFHD double scale_luma_to_limited_f(bit_depth depth) {
                    return luma_limited_span_factor * limited_base_scale_f(depth);
                }

                NPPDX_DECL_NCFHD double scale_luma_from_limited_f(bit_depth depth) {
                    return 1.0 / scale_luma_to_limited_f(depth);
                }

                template<typename PixelSpecTP>
                struct conversion_traits;

                template<bit_depth Depth>
                struct conversion_traits<PixelSpec<color_space::rgb, Depth, color_range::full>> {
                    NPPDX_DECL_SC identity_matrix from_rgb{};
                    NPPDX_DECL_SC identity_matrix to_rgb{};

                    NPPDX_DECL_SC double scale = scale_to_full_f(Depth);
                    NPPDX_DECL_SC double inv_scale = scale_from_full_f(Depth);
                    NPPDX_DECL_SC float offset = 0.0f;
                };

                template<bit_depth Depth>
                struct conversion_traits<PixelSpec<color_space::rgb, Depth, color_range::limited>> {
                    static_assert(Depth != bit_depth::normalized, "Limited range needs an integer bit depth");

                    NPPDX_DECL_SC identity_matrix from_rgb{};
                    NPPDX_DECL_SC identity_matrix to_rgb{};

                    NPPDX_DECL_SC double scale = scale_luma_to_limited_f(Depth);
                    NPPDX_DECL_SC double inv_scale = scale_luma_from_limited_f(Depth);
                    NPPDX_DECL_SC float offset = float(luma_limited_offset_factor * limited_base_scale_f(Depth));
                };

                template<bit_depth Depth, color_range RangeVP>
                struct yuv_common_traits;

                template<bit_depth Depth>
                struct yuv_common_traits<Depth, color_range::full> {
                    NPPDX_DECL_SC double scale = scale_to_full_f(Depth);
                    NPPDX_DECL_SC double inv_scale = scale_from_full_f(Depth);
                    NPPDX_DECL_SC float chroma_offset = float(chroma_offset_f(Depth));
                    NPPDX_DECL_SC vec<float, 3> offset = vec{Array{{0.0f, chroma_offset, chroma_offset}}};
                };

                template<bit_depth Depth>
                struct yuv_common_traits<Depth, color_range::limited> {
                    static_assert(Depth != bit_depth::normalized, "Limited range needs an integer bit depth");

                    NPPDX_DECL_SC diag_matrix<double, 3> scale = diag_matrix{limited_base_scale_f(Depth) *
                        vec{Array{{luma_limited_span_factor, chroma_limited_span_factor, chroma_limited_span_factor}}}};
                    NPPDX_DECL_SC diag_matrix<double, 3> inv_scale = diag_matrix{1.0 / scale.values};

                    NPPDX_DECL_SC float luma_offset = float(luma_limited_offset_factor * limited_base_scale_f(Depth));
                    NPPDX_DECL_SC float chroma_offset = float(chroma_limited_offset_factor * limited_base_scale_f(Depth));
                    NPPDX_DECL_SC vec<float, 3> offset = vec{Array{{luma_offset, chroma_offset, chroma_offset}}};
                };

                template<bit_depth Depth, color_range RangeVP>
                struct conversion_traits<PixelSpec<color_space::yuv_bt601, Depth, RangeVP>> :
                    public yuv_common_traits<Depth, RangeVP>
                {
                    NPPDX_DECL_SC matrix<double, 3, 3> from_rgb = rgb_to_yuv_bt601_matrix<double>;

                    NPPDX_DECL_SC matrix<double, 3, 3> to_rgb = yuv_bt601_to_rgb_matrix<double>;
                };

                template<bit_depth Depth, color_range RangeVP>
                struct conversion_traits<PixelSpec<color_space::yuv_bt709, Depth, RangeVP>> :
                    public yuv_common_traits<Depth, RangeVP>
                {
                    NPPDX_DECL_SC matrix<double, 3, 3> from_rgb = rgb_to_yuv_bt709_matrix<double>;

                    NPPDX_DECL_SC matrix<double, 3, 3> to_rgb = yuv_bt709_to_rgb_matrix<double>;
                };

                template<bit_depth Depth, color_range RangeVP>
                struct conversion_traits<PixelSpec<color_space::yuv_bt2020, Depth, RangeVP>> :
                    public yuv_common_traits<Depth, RangeVP>
                {
                    NPPDX_DECL_SC matrix<double, 3, 3> from_rgb = rgb_to_yuv_bt2020_matrix<double>;

                    NPPDX_DECL_SC matrix<double, 3, 3> to_rgb = yuv_bt2020_to_rgb_matrix<double>;
                };

                NPPDX_DECL_NCFHD bool is_yuv(color_space cs) {
                    return cs == color_space::yuv_bt601 || cs == color_space::yuv_bt709 || cs == color_space::yuv_bt2020;
                }

                NPPDX_DECL_NCFHD vec<float, 3> yuv_to_rgb_color_mat_multiply(const matrix<float, 3, 3>& mat, const vec<float, 3>& vec) {
                    return {{{
                        mat[0][0] * vec[0] +                      mat[0][2] * vec[2],
                        mat[1][0] * vec[0] + mat[1][1] * vec[1] + mat[1][2] * vec[2],
                        mat[2][0] * vec[0] + mat[2][1] * vec[1]
                    }}};
                }

                template<typename InPixelSpecTP, typename OutPixelSpecTP, typename CellCfg>
                __forceinline__ __device__ void remap(NPPCellData<CellCfg, float> cell_data) {
                    static_assert(CellCfg::value.channel_count == 3, "Color conversion requires 3 channels");

                    constexpr PixelProps InPSpc = InPixelSpecTP::value;
                    constexpr PixelProps OutPSpc = OutPixelSpecTP::value;

                    if constexpr (NPPDX_STD::is_same_v<InPixelSpecTP, OutPixelSpecTP>) {
                        return; // no-op
                    } else {
                        using InTrt = conversion_traits<InPixelSpecTP>;
                        using OutTrt = conversion_traits<OutPixelSpecTP>;

                        // The full conversion can be thought of as O_o + S_o * M_oi * S_i^ * (x - O_i) where the
                        // individual terms are matrices or vectors and ^ denotes matrix inverse. Both the input and
                        // output offsets, O_i and O_o, respectively, are zero in many cases, and the scale matrices S_i
                        // and S_o are often scalar, and diagonal at worst. S_o, M_oi, and S_i^ are known at compile
                        // time and can be premultiplied. Because of FLOP instruction fusion, this is, however, not
                        // always optimal. In particular, an outermost multiplication (when O_o is zero) affords
                        // additional fusion opportunities further in the pipeline. The leftmost S_o factor of the
                        // second term already plays this role, but further FLOP elisions are possible when rewriting
                        // the term as (S_o * S_i^) * (S_i * M_oi * S_i^) * (x - O_i). When S_i is scalar, the middle
                        // factor is equal to M_oi.
                        // The FLOPs that can be elided are multiplication by 1.0f and addition of _negative_ zero
                        // (equivalently, the subtraction of positive zero). Notably, multiplication by zero cannot be
                        // folded into a zero value at compile time due to the possibility of the other operand being
                        // NaN, infinite, or a signed zero.

                        // Specialize for the same-color-space case to reduce flop-count and improve accuracy.
                        constexpr bool is_same_color_space = InPSpc.cs == OutPSpc.cs;
                        constexpr auto color_matrix = NPPDX_CE_TERNARY(
                            is_same_color_space, identity_matrix{}, OutTrt::from_rgb * InTrt::to_rgb);

                        constexpr bool has_trivial_left_scale =
                            InPSpc.range_depth == OutPSpc.range_depth && InPSpc.range == OutPSpc.range &&
                            (InPSpc.range == color_range::full || is_yuv(InPSpc.cs) == is_yuv(OutPSpc.cs));
                        constexpr auto left_scale = mat_cast<float>(NPPDX_CE_TERNARY(
                            has_trivial_left_scale, identity_matrix{}, OutTrt::scale * InTrt::inv_scale));

                        constexpr bool has_nonscalar_in_scale = InPSpc.range == color_range::limited && is_yuv(InPSpc.cs);
                        constexpr auto conj_color_matrix = mat_cast<float>(NPPDX_CE_TERNARY(
                            has_nonscalar_in_scale, InTrt::scale * color_matrix * InTrt::inv_scale, color_matrix));

                        constexpr bool is_yuv_to_rgb = is_yuv(InPSpc.cs) && OutPSpc.cs == color_space::rgb;

                        #pragma unroll
                        for (int y = 0; y < int(CellCfg::CellSize::Y); ++y) {
                            #pragma unroll
                            for (int x = 0; x < int(CellCfg::CellSize::X); ++x) {
                                const int2 pos{x, y};
                                const vec<float, 3> px0 = cell_data.get_pixel(pos) - copy(InTrt::offset);
                                const vec<float, 3> px1 = left_scale * NPPDX_CE_TERNARY(is_yuv_to_rgb,
                                    yuv_to_rgb_color_mat_multiply(conj_color_matrix, px0),
                                    conj_color_matrix * px0);
                                const vec<float, 3> out_off_vec = NPPDX_CE_TERNARY(
                                    (NPPDX_STD::is_same_v<NPPDX_STD::decay_t<decltype(OutTrt::offset)>, float>),
                                    (vec<float, 3>::uniform(OutTrt::offset)),
                                    OutTrt::offset);
                                const vec<float, 3> px2 = vec_apply([](float a, float b) {
                                    return a == 0 ? b : a + b;
                                }, out_off_vec, px1); // Force NO-OP if left summand, known at compile time, is zero.
                                cell_data.set_pixel(pos, px2);
                            }
                        }
                    }
                }
            } // namespace color_conversion

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_OPERATIONS_HPP
