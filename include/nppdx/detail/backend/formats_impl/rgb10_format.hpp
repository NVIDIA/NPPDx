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

#ifndef NPPDX_DETAIL_BACKEND_INGEST_EXGEST_RGB10_FORMAT_BACKEND_HPP
#define NPPDX_DETAIL_BACKEND_INGEST_EXGEST_RGB10_FORMAT_BACKEND_HPP

#include <cstdint>
#include "nppdx/detail/backend/constants.hpp"
#include "nppdx/detail/backend/formats_impl/format_backend.hpp"
#include "nppdx/detail/backend/formats_impl/clamp_utils.hpp"

namespace nppdx {
    namespace detail {
        namespace backend {

// Fast path control (from NPP)
#ifndef USE_FAST_PATH
#    define USE_FAST_PATH 1
#endif

            // A pixel is one whole 32-bit word, so a row is cell_width words and the
            // cell base is nCellX * cell_width * 4. The widest store the layout allows
            // therefore follows from cell_width alone, and never exceeds 16.
            template<unsigned CellWidth>
            __forceinline__ __device__ constexpr unsigned rgb10_row_store_bytes() {
                return (CellWidth % 4u == 0u) ? 16u : ((CellWidth % 2u == 0u) ? 8u : 4u);
            }

            // Unpacks a row of CellWidth pixel words into the three channels. The load
            // side has no width choice to make - a pixel is exactly one word - so the
            // only axis is whether the row is 4-byte aligned. RShift and BShift place
            // the R and B fields; G is always bits [19:10].
            template<unsigned CellWidth, bool Aligned, unsigned RShift, unsigned BShift>
            __forceinline__ __device__ void load_rgb10_row(const uint8_t* p, float* ch0, float* ch1, float* ch2,
                                                           unsigned int d) {
#pragma unroll
                for (unsigned int col = 0; col < CellWidth; ++col) {
                    const uint32_t px = load_sample_at<uint32_t, Aligned>(p + (size_t)col * sizeof(uint32_t));
                    ch0[d + col]      = float((px >> RShift) & 0x3FF); // R
                    ch1[d + col]      = float((px >> 10) & 0x3FF);     // G
                    ch2[d + col]      = float((px >> BShift) & 0x3FF); // B
                }
            }

            // alphaBits is already in place in bits [31:30], or zero.
            template<bool Clip, unsigned CellWidth, unsigned RShift, unsigned BShift>
            __forceinline__ __device__ void pack_rgb10_row(const float* ch0, const float* ch1, const float* ch2,
                                                           unsigned int d, uint32_t alphaBits,
                                                           uint32_t (&w)[CellWidth]) {
#pragma unroll
                for (unsigned int i = 0; i < CellWidth; ++i) {
                    if constexpr (Clip) {
                        w[i] = (uint32_t(fclampf<bit_depth::bpp_10u>(ch0[d + i])) << RShift) |
                               (uint32_t(fclampf<bit_depth::bpp_10u>(ch1[d + i])) << 10) |
                               (uint32_t(fclampf<bit_depth::bpp_10u>(ch2[d + i])) << BShift) | alphaBits;
                    } else {
                        // Deliberately unmasked, matching the long-standing behaviour: an
                        // out-of-range sample bleeds into the next field rather than wrapping.
                        w[i] = (uint32_t(ch0[d + i]) << RShift) | (uint32_t(ch1[d + i]) << 10) |
                               (uint32_t(ch2[d + i]) << BShift) | alphaBits;
                    }
                }
            }

            // Writes a row of pre-packed pixel words. StoreBytes is a template argument,
            // so each instantiation is a straight run of stores carrying no test. Wider
            // stores matter because a partial sector write costs a read-modify-write and
            // stores do not merge across instructions: at <8,1> a lane owns 32 bytes, so
            // eight 32-bit stores revisit the same 32 sectors eight times where two
            // 128-bit stores visit them twice. StoreBytes 1 goes byte by byte, which is
            // what a stride that is not a multiple of 4 needs.
            template<unsigned CellWidth, unsigned StoreBytes>
            __forceinline__ __device__ void store_rgb10_row(uint8_t* p, const uint32_t (&w)[CellWidth]) {
                static_assert(StoreBytes != 16u || (CellWidth % 4u) == 0u, "16-byte stores need cell_width % 4");
                static_assert(StoreBytes != 8u || (CellWidth % 2u) == 0u, "8-byte stores need cell_width % 2");

                if constexpr (StoreBytes == 16u) {
                    word128* const o = reinterpret_cast<word128*>(p);
#pragma unroll
                    for (unsigned int i = 0; i < CellWidth / 4u; ++i) {
                        word128 v;
                        v.w[0] = w[i * 4u + 0u];
                        v.w[1] = w[i * 4u + 1u];
                        v.w[2] = w[i * 4u + 2u];
                        v.w[3] = w[i * 4u + 3u];
                        o[i]   = v;
                    }
                } else if constexpr (StoreBytes == 8u) {
                    uint64_t* const o = reinterpret_cast<uint64_t*>(p);
#pragma unroll
                    for (unsigned int i = 0; i < CellWidth / 2u; ++i) {
                        o[i] = (uint64_t)w[i * 2u] | ((uint64_t)w[i * 2u + 1u] << 32);
                    }
                } else if constexpr (StoreBytes == 4u) {
                    uint32_t* const o = reinterpret_cast<uint32_t*>(p);
#pragma unroll
                    for (unsigned int i = 0; i < CellWidth; ++i) {
                        o[i] = w[i];
                    }
                } else {
#pragma unroll
                    for (unsigned int i = 0; i < CellWidth; ++i) {
#pragma unroll
                        for (unsigned int b = 0; b < 4u; ++b) {
                            p[i * 4u + b] = (uint8_t)(w[i] >> (8u * b));
                        }
                    }
                }
            }

            // How wide a store the plane and the stride actually permit.
            __forceinline__ __device__ unsigned int rgb10_available_align(const void* plane, size_t stride) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(plane) | (uintptr_t)stride;
                if ((a & 15u) == 0u) {
                    return 16u;
                }
                if ((a & 7u) == 0u) {
                    return 8u;
                }
                if ((a & 3u) == 0u) {
                    return 4u;
                }
                return 1u;
            }

            // Dispatches to the widest store both the layout and the pointer allow.
            // Alignment is not a separate concern from width; it just caps it.
            template<bool Clip, unsigned CellWidth>
            __forceinline__ __device__ void store_rgb10_row_dispatch(uint8_t* p, const uint32_t (&w)[CellWidth],
                                                                     unsigned int available) {
                constexpr unsigned int natural = rgb10_row_store_bytes<CellWidth>();
                const unsigned int     use     = available < natural ? available : natural;

                if constexpr (natural == 16u) {
                    switch (use) {
                        case 16u: store_rgb10_row<CellWidth, 16u>(p, w); return;
                        case 8u: store_rgb10_row<CellWidth, 8u>(p, w); return;
                        case 4u: store_rgb10_row<CellWidth, 4u>(p, w); return;
                        default: store_rgb10_row<CellWidth, 1u>(p, w); return;
                    }
                } else if constexpr (natural == 8u) {
                    switch (use) {
                        case 8u: store_rgb10_row<CellWidth, 8u>(p, w); return;
                        case 4u: store_rgb10_row<CellWidth, 4u>(p, w); return;
                        default: store_rgb10_row<CellWidth, 1u>(p, w); return;
                    }
                } else {
                    switch (use) {
                        case 4u: store_rgb10_row<CellWidth, 4u>(p, w); return;
                        default: store_rgb10_row<CellWidth, 1u>(p, w); return;
                    }
                }
            }

            template<unsigned RShift, unsigned BShift, bool HasAlpha>
            struct rgb10_family_backend {
                static constexpr bool is_implemented = true;

                // The alpha sample arrives in 10-bit units and is rounded to the nearest of the field's four
                // levels. It saturates even without clip: a value past 3 would spill out of the field.
                __forceinline__ __device__ static uint32_t alpha_bits(float alpha) {
                    if constexpr (HasAlpha) {
                        return uint32_t(fclampf<static_cast<bit_depth>(2)>(alpha * (3.0f / 1023.0f))) << 30;
                    } else {
                        (void)alpha;
                        return 0u;
                    }
                }

                template<bool Aligned, typename CellDataType>
                __forceinline__ __device__ static void fast_load_impl(const uint8_t** src, const size_t* stride,
                                                                      CellDataType& cell, int32_t nCellX,
                                                                      int32_t nCellY) {
                    float*         ch0       = cell.channel_ptr(0);
                    float*         ch1       = cell.channel_ptr(1);
                    float*         ch2       = cell.channel_ptr(2);
                    const uint8_t* srcPlane  = src[0];
                    const size_t   srcStride = stride[0];

                    constexpr unsigned int cell_width  = CellDataType::cell_cfg.size.x;
                    constexpr unsigned int cell_height = CellDataType::cell_cfg.size.y;

                    // Fast path - no boundary checking, assumes cell fits entirely
                    const uint8_t* src0 =
                        srcPlane + nCellY * cell_height * srcStride + nCellX * cell_width * sizeof(uint32_t);

#pragma unroll
                    for (unsigned int row = 0; row < cell_height; ++row) {
                        load_rgb10_row<cell_width, Aligned, RShift, BShift>(src0 + row * srcStride, ch0, ch1, ch2,
                                                                            row * cell_width);
                    }
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void fast_load(const uint8_t** src, const size_t* stride,
                                                                 CellDataType& cell, int32_t nCellX, int32_t nCellY) {
                    if (plane_is_T_aligned<uint32_t>(src[0], stride[0])) {
                        fast_load_impl<true>(src, stride, cell, nCellX, nCellY);
                    } else {
                        fast_load_impl<false>(src, stride, cell, nCellX, nCellY);
                    }
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void fast_save(uint8_t** dst, const size_t* stride, bool clip,
                                                                 float alpha, const CellDataType& cell,
                                                                 const int32_t nCellX, const int32_t nCellY) {
                    const uint32_t alphaBits = alpha_bits(alpha);
                    const float*   ch0       = cell.channel_ptr(0);
                    const float* ch1 = cell.channel_ptr(1);
                    const float* ch2 = cell.channel_ptr(2);

                    constexpr unsigned int cell_width  = CellDataType::cell_cfg.size.x;
                    constexpr unsigned int cell_height = CellDataType::cell_cfg.size.y;

                    uint8_t*     dstPlane  = dst[0];
                    const size_t dstStride = stride[0];
                    uint8_t*     dst0 =
                        dstPlane + nCellY * cell_height * dstStride + nCellX * cell_width * sizeof(uint32_t);

                    // compute the available alignment
                    const unsigned int available = rgb10_available_align(dstPlane, dstStride);

#pragma unroll
                    for (unsigned int row = 0; row < cell_height; ++row) {
                        uint8_t*           dstRow  = dst0 + row * dstStride;
                        const unsigned int dataOff = row * cell_width;

                        uint32_t words[cell_width];
                        if (clip) {
                            pack_rgb10_row<true, cell_width, RShift, BShift>(ch0, ch1, ch2, dataOff, alphaBits, words);
                            store_rgb10_row_dispatch<true, cell_width>(dstRow, words, available);
                        } else {
                            pack_rgb10_row<false, cell_width, RShift, BShift>(ch0, ch1, ch2, dataOff, alphaBits, words);
                            store_rgb10_row_dispatch<false, cell_width>(dstRow, words, available);
                        }
                    }
                }

                template<bool Aligned, typename CellDataType>
                __forceinline__ __device__ static void safe_load_impl(const uint8_t** src, const size_t* stride,
                                                                      CellDataType& cell, const int32_t nCellX,
                                                                      const int32_t nCellY, const uint32_t imageWidth,
                                                                      const uint32_t imageHeight) {
                    float* ch0 = cell.channel_ptr(0);
                    float* ch1 = cell.channel_ptr(1);
                    float* ch2 = cell.channel_ptr(2);

                    const int32_t basePixelX = nCellX * CellDataType::cell_cfg.size.x;
                    const int32_t basePixelY = nCellY * CellDataType::cell_cfg.size.y;

#if USE_FAST_PATH
                    if (basePixelX >= 0 && (basePixelX + CellDataType::cell_cfg.size.x - 1) < imageWidth &&
                        basePixelY >= 0 && (basePixelY + CellDataType::cell_cfg.size.y - 1) < imageHeight) {
                        fast_load_impl<Aligned>(src, stride, cell, (uint32_t)nCellX, (uint32_t)nCellY);
                        return;
                    }
#endif

                    const uint8_t*    srcPlane    = src[0];
                    const size_t      srcStride   = stride[0];
                    constexpr int32_t cell_width  = CellDataType::cell_cfg.size.x;
                    constexpr int32_t cell_height = CellDataType::cell_cfg.size.y;

                    // Process each row
#pragma unroll
                    for (int32_t row = 0; row < cell_height; ++row) {
                        const int32_t  pixelY  = basePixelY + row;
                        const int32_t  clampY  = nppdx_max(0, nppdx_min(pixelY, (int32_t)imageHeight - 1));
                        const int32_t  dataOff = row * cell_width;
                        const uint8_t* rowPtr  = srcPlane + clampY * srcStride;

                        // Get edge pixels for clamping
                        const uint32_t leftEdgePixel = load_sample_at<uint32_t, Aligned>(rowPtr);
                        const uint32_t rightEdgePixel =
                            load_sample_at<uint32_t, Aligned>(rowPtr + (size_t)(imageWidth - 1) * sizeof(uint32_t));
                        const float leftR = float((leftEdgePixel >> RShift) & 0x3FF);
                        const float    leftG          = float((leftEdgePixel >> 10) & 0x3FF);
                        const float    leftB          = float((leftEdgePixel >> BShift) & 0x3FF);
                        const float    rightR         = float((rightEdgePixel >> RShift) & 0x3FF);
                        const float    rightG         = float((rightEdgePixel >> 10) & 0x3FF);
                        const float    rightB         = float((rightEdgePixel >> BShift) & 0x3FF);

                        // Step 1: Pre-fill with edge values (fully unrollable)
#pragma unroll
                        for (int i = 0; i < cell_width; ++i) {
                            const int32_t imgX = basePixelX + i;
                            // Use left edge for pixels off left, right edge for pixels off right
                            ch0[dataOff + i] = (imgX < 0) ? leftR : rightR;
                            ch1[dataOff + i] = (imgX < 0) ? leftG : rightG;
                            ch2[dataOff + i] = (imgX < 0) ? leftB : rightB;
                        }

                        // Step 2: Overwrite valid pixels (fully unrollable with conditional)
#pragma unroll
                        for (int i = 0; i < cell_width; ++i) {
                            const int32_t imgX = basePixelX + i;
                            if (imgX >= 0 && imgX < (int32_t)imageWidth) {
                                const uint32_t pixel = load_sample_at<uint32_t, Aligned>(
                                    rowPtr + (size_t)imgX * sizeof(uint32_t));
                                ch0[dataOff + i] = float((pixel >> RShift) & 0x3FF);
                                ch1[dataOff + i] = float((pixel >> 10) & 0x3FF);
                                ch2[dataOff + i] = float((pixel >> BShift) & 0x3FF);
                            }
                        }
                    }
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_load(const uint8_t** src, const size_t* stride,
                                                                 CellDataType& cell, const int32_t nCellX,
                                                                 const int32_t nCellY, const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    if (plane_is_T_aligned<uint32_t>(src[0], stride[0])) {
                        safe_load_impl<true>(src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                    } else {
                        safe_load_impl<false>(src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                    }
                }

                template<bool Clip, bool Aligned, typename CellDataType>
                __forceinline__ __device__ static void safe_save_impl(uint8_t** dst, const size_t* stride,
                                                                      const CellDataType& cell, const int32_t nCellX,
                                                                      const int32_t nCellY, const uint32_t imageWidth,
                                                                      const uint32_t imageHeight, uint32_t alphaBits) {
                    const float* ch0 = cell.channel_ptr(0);
                    const float* ch1 = cell.channel_ptr(1);
                    const float* ch2 = cell.channel_ptr(2);

                    const int32_t basePixelX = nCellX * CellDataType::cell_cfg.size.x;
                    const int32_t basePixelY = nCellY * CellDataType::cell_cfg.size.y;

                    uint8_t*               dstPlane    = dst[0];
                    const size_t           dstStride   = stride[0];
                    constexpr unsigned int cell_width  = CellDataType::cell_cfg.size.x;
                    constexpr int32_t      cell_height = CellDataType::cell_cfg.size.y;
                    uint8_t*               dst0 =
                        dstPlane + nCellY * cell_height * dstStride + nCellX * cell_width * sizeof(uint32_t);

                    const int32_t validPixels = nppdx_min((int32_t)cell_width, (int32_t)imageWidth - basePixelX);
                    if (validPixels <= 0)
                        return;

                    // Process each row
#pragma unroll
                    for (int32_t row = 0; row < cell_height; ++row) {
                        const int32_t pixelY = basePixelY + row;
                        if ((pixelY >= 0) && (pixelY < (int32_t)imageHeight)) {
                            uint8_t* const dstRow = dst0 + row * dstStride;

                            // Packing the whole row and storing only the valid prefix
                            // keeps the pack loop at a compile-time trip count; the
                            // columns past the edge are cell data that simply is not
                            // written out.
                            uint32_t words[cell_width];
                            pack_rgb10_row<Clip, cell_width, RShift, BShift>(ch0, ch1, ch2, row * cell_width,
                                                                             alphaBits, words);

                            for (int32_t i = 0; i < validPixels; ++i) {
                                store_sample_at<uint32_t, Aligned>(dstRow + (size_t)i * sizeof(uint32_t), words[i]);
                            }
                        }
                    }
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_save(uint8_t** dst, const size_t* stride, bool clip,
                                                                 float alpha, const CellDataType& cell,
                                                                 const int32_t nCellX, const int32_t nCellY,
                                                                 const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    const int32_t basePixelX = nCellX * CellDataType::cell_cfg.size.x;
                    const int32_t basePixelY = nCellY * CellDataType::cell_cfg.size.y;

#if USE_FAST_PATH
                    if (basePixelX >= 0 && (basePixelX + CellDataType::cell_cfg.size.x - 1) < imageWidth &&
                        basePixelY >= 0 && (basePixelY + CellDataType::cell_cfg.size.y - 1) < imageHeight) {
                        fast_save(dst, stride, clip, alpha, cell, (uint32_t)nCellX, (uint32_t)nCellY);
                        return;
                    }
#endif

                    const uint32_t alphaBits = alpha_bits(alpha);
                    const bool     aligned   = plane_is_T_aligned<uint32_t>(dst[0], stride[0]);
                    if (clip) {
                        if (aligned) {
                            safe_save_impl<true, true>(dst, stride, cell, nCellX, nCellY, imageWidth, imageHeight,
                                                       alphaBits);
                        } else {
                            safe_save_impl<true, false>(dst, stride, cell, nCellX, nCellY, imageWidth, imageHeight,
                                                        alphaBits);
                        }
                    } else {
                        if (aligned) {
                            safe_save_impl<false, true>(dst, stride, cell, nCellX, nCellY, imageWidth, imageHeight,
                                                        alphaBits);
                        } else {
                            safe_save_impl<false, false>(dst, stride, cell, nCellX, nCellY, imageWidth, imageHeight,
                                                         alphaBits);
                        }
                    }
                }
            };

            // [29:20] R, [19:10] G, [9:0] B. FFmpeg x2rgb10le; not r210, which is the same
            // fields big-endian.
            template<>
            struct format_backend<packing_format::rgb10> : rgb10_family_backend<20, 0, false> {};

            // [31:30] A, [29:20] B, [19:10] G, [9:0] R. FFmpeg x2bgr10le with alpha in the
            // top bits; DXGI_FORMAT_R10G10B10A2_UNORM.
            template<>
            struct format_backend<packing_format::a2bgr10> : rgb10_family_backend<0, 20, true> {};

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_INGEST_EXGEST_RGB10_FORMAT_BACKEND_HPP