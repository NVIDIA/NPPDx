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

#ifndef NPPDX_DETAIL_BACKEND_INGEST_EXGEST_YUV422_PACKED_FAMILY_HPP
#define NPPDX_DETAIL_BACKEND_INGEST_EXGEST_YUV422_PACKED_FAMILY_HPP

#include <cstdint>
#include "nppdx/detail/utils/force_align.hpp"
#include "nppdx/detail/backend/constants.hpp"
#include "nppdx/detail/backend/formats_impl/format_backend.hpp"
#include "nppdx/detail/backend/formats_impl/clamp_utils.hpp"

namespace nppdx {
    namespace detail {
        namespace backend {

            // YUV422 Packed backend

// Fast path control (from NPP)
#ifndef USE_FAST_PATH
#    define USE_FAST_PATH 1
#endif

            // YUV 4:2:2 packed format helpers (Y0 U01 Y1 V01 pattern)
            // CHY0: position of first Y (usually 0)
            // CHY1: position of second Y (usually 2)
            // CHU: position of U (usually 1)
            // CHV: position of V (usually 3)
            // Template parameters allow handling different bit depths and channel orders

            //4:2:2 packed template - fast path (no boundary checking)
            //
            // InputShift: right-shifts each integer sample before float conversion, for formats that
            // pack their data in the upper bits of a wider container (Y210: 10-bit data in upper 10
            // of uint16 → InputShift = 6). Default 0 → no shift, byte-identical to plain `float(src)`.
            template<typename T, int CHY0, int CHY1, int CHU, int CHV, int InputShift = 0,
                     typename CellDataType>
            __forceinline__ __device__ void load_yuv_422_packed(const uint8_t** src, const size_t* stride,
                                                                CellDataType& cell, uint32_t nCellX, uint32_t nCellY) {
                float* ch0 = cell.channel_ptr(0); // Y channel
                float* ch1 = cell.channel_ptr(1); // U channel
                float* ch2 = cell.channel_ptr(2); // V channel

                constexpr unsigned int num_pairs      = CellDataType::cell_width / 2; // 4:2:2 has 2 Y per UV pair
                constexpr unsigned int block_elements = num_pairs * 4;                // 4 channels per pair

                constexpr unsigned int cell_height = CellDataType::cell_height;
                constexpr unsigned int cell_width  = CellDataType::cell_width;


#pragma pack(push, 1)
                struct PixelBlock {
                    union {
                        T                                      ch[block_elements];
                        ForceAlign<block_elements * sizeof(T)> _align;
                    };
                };
#pragma pack(pop)

                const uint8_t* srcPlane  = src[0];
                const size_t   srcStride = stride[0];


                // Fast path - no boundary checking, assumes cell fits entirely
                const size_t src0 = (size_t)srcPlane + nCellY * cell_height * srcStride + nCellX * sizeof(PixelBlock);

                // Process each row
#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    const size_t       srcRow  = src0 + row * srcStride;
                    PixelBlock         block   = *(PixelBlock*)srcRow;
                    const unsigned int dataOff = row * cell_width;

                    // Extract Y, U, V from packed format
#pragma unroll
                    for (unsigned int p = 0; p < num_pairs; ++p) {
                        const unsigned int blockOff = p * 4;
                        const unsigned int pixOff   = p * 2;

                        ch0[dataOff + pixOff]     = float(block.ch[CHY0 + blockOff] >> InputShift);
                        ch0[dataOff + pixOff + 1] = float(block.ch[CHY1 + blockOff] >> InputShift);
                        ch1[dataOff + pixOff]     = float(block.ch[CHU + blockOff] >> InputShift);
                        ch1[dataOff + pixOff + 1] = float(block.ch[CHU + blockOff] >> InputShift); // duplicate U
                        ch2[dataOff + pixOff]     = float(block.ch[CHV + blockOff] >> InputShift);
                        ch2[dataOff + pixOff + 1] = float(block.ch[CHV + blockOff] >> InputShift); // duplicate V
                    }
                }

            } //load_yuv_422_packed

            //4:2:2 packed template - fast path save (no boundary checking)
            //
            // OutputShift: left-shifts the rounded sample after the (T) cast, for formats that pack
            // their data in the upper bits of a wider container (Y210: 10-bit data in upper 10 of
            // uint16 → Depth = bpp_10u, OutputShift = 6). Default 0 → no shift, byte-identical to
            // the original cast.
            template<typename T, bit_depth Depth, int CHY0, int CHY1, int CHU, int CHV,
                     int OutputShift = 0, typename CellDataType>
            __forceinline__ __device__ void save_yuv_422_packed(uint8_t** dst, const size_t* stride, bool clip,
                                                                float alpha, const CellDataType& cell, uint32_t nCellX,
                                                                uint32_t nCellY) {
                NPPDX_ASSERT_EXGEST_CELL(CellDataType);
                (void)alpha; // unused for YUV_422 formats

                const float* ch0 = cell.channel_ptr(0); // Y channel
                const float* ch1 = cell.channel_ptr(1); // U channel
                const float* ch2 = cell.channel_ptr(2); // V channel

                constexpr unsigned int cell_height = CellDataType::cell_height;
                constexpr unsigned int cell_width  = CellDataType::cell_width;

                constexpr unsigned int num_pairs      = cell_width / 2; // 4:2:2 has 2 Y per UV pair
                constexpr unsigned int block_elements = num_pairs * 4;  // 4 channels per pair

#pragma pack(push, 1)
                struct PixelBlock {
                    union {
                        T                                      ch[block_elements];
                        ForceAlign<block_elements * sizeof(T)> _align;
                    };
                };
#pragma pack(pop)

                uint8_t*     dstPlane  = dst[0];
                const size_t dstStride = stride[0];
                const size_t dst0 = (size_t)dstPlane + nCellY * cell_height * dstStride + nCellX * sizeof(PixelBlock);


                PixelBlock block;

                // Process each row
#pragma unroll
                for (unsigned int row = 0; row < cell_height; ++row) {
                    const size_t       dstRow  = dst0 + row * dstStride;
                    const unsigned int dataOff = row * cell_width;

                    // Pack Y, U, V into packed format
                    if (clip) {
#pragma unroll
                        for (unsigned int p = 0; p < num_pairs; ++p) {
                            const unsigned int blockOff = p * 4;
                            const unsigned int pixOff   = p * 2;

                            block.ch[CHY0 + blockOff] =
                                (T)((uint16_t)fclampf<Depth>(ch0[dataOff + pixOff]) << OutputShift);
                            block.ch[CHY1 + blockOff] =
                                (T)((uint16_t)fclampf<Depth>(ch0[dataOff + pixOff + 1]) << OutputShift);
                            block.ch[CHU + blockOff]  = (T)((uint16_t)fclampf<Depth>(
                                (ch1[dataOff + pixOff] + ch1[dataOff + pixOff + 1]) * 0.5f) << OutputShift);
                            block.ch[CHV + blockOff]  = (T)((uint16_t)fclampf<Depth>(
                                (ch2[dataOff + pixOff] + ch2[dataOff + pixOff + 1]) * 0.5f) << OutputShift);
                        }
                    } else {
#pragma unroll
                        for (unsigned int p = 0; p < num_pairs; ++p) {
                            const unsigned int blockOff = p * 4;
                            const unsigned int pixOff   = p * 2;

                            block.ch[CHY0 + blockOff] = (T)((uint16_t)(ch0[dataOff + pixOff]) << OutputShift);
                            block.ch[CHY1 + blockOff] = (T)((uint16_t)(ch0[dataOff + pixOff + 1]) << OutputShift);
                            block.ch[CHU + blockOff]  = (T)((uint16_t)(
                                (ch1[dataOff + pixOff] + ch1[dataOff + pixOff + 1]) * 0.5f) << OutputShift);
                            block.ch[CHV + blockOff]  = (T)((uint16_t)(
                                (ch2[dataOff + pixOff] + ch2[dataOff + pixOff + 1]) * 0.5f) << OutputShift);
                        }
                    }

                    *(PixelBlock*)dstRow = block;
                }

            } //save_yuv_422_packed

            // Safe path: same pattern as safe_load_Nchoose3 (needLeft, one edge, single loop, no prevClampY).
            // Packed layout: 4 elements per pair (Y0,U,Y1,V); cell_width/2 pairs per row.
            template<typename T, int CHY0, int CHY1, int CHU, int CHV, int InputShift, bool Aligned,
                     typename CellDataType>
            __forceinline__ __device__ void safe_load_yuv_422_packed_impl(const uint8_t** src, const size_t* stride,
                                                                          CellDataType& cell, int32_t nCellX,
                                                                          int32_t nCellY, int32_t imageWidth,
                                                                          int32_t imageHeight) {
                constexpr int32_t cell_width  = CellDataType::cell_width;
                constexpr int32_t cell_height = CellDataType::cell_height;

                const int32_t basePixelX = nCellX * cell_width;
                const int32_t basePixelY = nCellY * cell_height;

#if USE_FAST_PATH
                constexpr size_t packed_align = (cell_width / 2) * 4 * sizeof(T);
                if (basePixelX >= 0 && basePixelX + cell_width - 1 < imageWidth && basePixelY >= 0 &&
                    basePixelY + cell_height - 1 < imageHeight && (stride[0] % packed_align) == 0 &&
                    (reinterpret_cast<uintptr_t>(src[0]) % packed_align) == 0) {
                    load_yuv_422_packed<T, CHY0, CHY1, CHU, CHV, InputShift>(src, stride, cell, nCellX, nCellY);
                    return;
                }
#endif

                constexpr int32_t elements_per_pair = 4;
                float*            ch0               = cell.channel_ptr(0);
                float*            ch1               = cell.channel_ptr(1);
                float*            ch2               = cell.channel_ptr(2);
                const uint8_t*    srcPlane          = src[0];
                const size_t      srcStride         = stride[0];
                const bool        needLeft          = (basePixelX < 0);

                // Last complete pair (4:2:2 is even-width; odd-width last pixel gets replicate, not partial read)
                const int32_t lastCompletePairIdx = (imageWidth / 2) - 1;
                const bool    hasCompletePair     = (lastCompletePairIdx >= 0);

                // Width 1 has no complete pair: only the first two elements of pair 0 are in the
                // image, Y0 and one chroma sample. The other chroma is cloned from it.
                static_assert(CHY0 < 2 && (CHU < 2) != (CHV < 2),
                              "the first two elements of a pair must be Y0 and one chroma sample");
                constexpr int32_t CHC = CHU < 2 ? CHU : CHV;

                // Indexes elements of one row. An odd stride leaves a 16-bit container
                // misaligned, and that faults rather than degrading, so the unaligned
                // instantiation reads each element byte by byte. Subscript syntax is
                // kept so the element arithmetic below reads the same either way.
                struct RowReader {
                    const uint8_t* p;
                    __forceinline__ __device__ T operator[](int32_t element) const {
                        return load_sample_at<T, Aligned>(p + (size_t)element * sizeof(T));
                    }
                };

#pragma unroll
                for (int32_t row = 0; row < cell_height; ++row) {
                    const int32_t pixelY     = basePixelY + row;
                    const int32_t clampY     = nppdx_max(0, nppdx_min(pixelY, imageHeight - 1));
                    const int32_t dataOffset = row * cell_width;

                    const RowReader rowPtr {srcPlane + clampY * srcStride};

                    // One edge (left or right). Left replicate = first in pair; right replicate = second in pair. Right edge: from last complete pair (odd-width: ignore partial pair).
                    float edgeY0, edgeY1, edgeU, edgeV;
                    if (!hasCompletePair) {
                        edgeY0 = float(rowPtr[CHY0] >> InputShift);
                        edgeY1 = edgeY0;
                        edgeU  = float(rowPtr[CHC] >> InputShift);
                        edgeV  = edgeU;
                    } else if (needLeft) {
                        edgeY0 = float(rowPtr[0 * elements_per_pair + CHY0] >> InputShift);
                        edgeY1 = edgeY0; // left edge: replicate first in pair only
                        edgeU  = float(rowPtr[0 * elements_per_pair + CHU] >> InputShift);
                        edgeV  = float(rowPtr[0 * elements_per_pair + CHV] >> InputShift);
                    } else {
                        edgeY0 = float(rowPtr[lastCompletePairIdx * elements_per_pair + CHY1] >> InputShift);
                        edgeY1 = edgeY0; // right edge: replicate second in pair only
                        edgeU  = float(rowPtr[lastCompletePairIdx * elements_per_pair + CHU] >> InputShift);
                        edgeV  = float(rowPtr[lastCompletePairIdx * elements_per_pair + CHV] >> InputShift);
                    }

                    // Single loop (full cell_width, unrollable): in bounds -> fetch from pair, else -> replicate edge
#pragma unroll
                    for (int32_t i = 0; i < cell_width; ++i) {
                        const int32_t imgX = basePixelX + i;
                        if (imgX >= 0 && imgX < imageWidth) {
                            const int32_t pairIdx        = imgX / 2;
                            const bool    isSecondInPair = (imgX & 1) != 0;
                            if (hasCompletePair && pairIdx <= lastCompletePairIdx) {
                                const int32_t off   = pairIdx * elements_per_pair;
                                ch0[dataOffset + i] = float(rowPtr[off + (isSecondInPair ? CHY1 : CHY0)] >> InputShift);
                                ch1[dataOffset + i] = float(rowPtr[off + CHU] >> InputShift);
                                ch2[dataOffset + i] = float(rowPtr[off + CHV] >> InputShift);
                            } else {
                                // Odd width last pixel: default = clone from second pixel of last complete pair.
                                // 4 overrides when incomplete pair (slots 0,1) layout is known: new Y + clone chroma.
                                if (hasCompletePair) {
                                    const int32_t off_prev = lastCompletePairIdx * elements_per_pair;
                                    const int32_t off_inc  = (lastCompletePairIdx + 1) * elements_per_pair;
                                    // Override 1: Y0 @ 0, U @ 1 -> new Y from 0, U from 1, V cloned
                                    if constexpr ((CHY0 == 0 || CHY1 == 0) && CHU == 1) {
                                        ch0[dataOffset + i] = float(rowPtr[off_inc + 0] >> InputShift);
                                        ch1[dataOffset + i] = float(rowPtr[off_inc + 1] >> InputShift);
                                        ch2[dataOffset + i] = float(rowPtr[off_prev + CHV] >> InputShift);
                                    }
                                    // Override 2: Y0 @ 0, V @ 1 -> new Y from 0, V from 1, U cloned
                                    else if constexpr ((CHY0 == 0 || CHY1 == 0) && CHV == 1) {
                                        ch0[dataOffset + i] = float(rowPtr[off_inc + 0] >> InputShift);
                                        ch1[dataOffset + i] = float(rowPtr[off_prev + CHU] >> InputShift);
                                        ch2[dataOffset + i] = float(rowPtr[off_inc + 1] >> InputShift);
                                    }
                                    // Override 3: Y0 @ 0, Y1 @ 1 -> new Y from 0, clone U and V
                                    else if constexpr ((CHY0 == 0 && CHY1 == 1) || (CHY1 == 0 && CHY0 == 1)) {
                                        ch0[dataOffset + i] = float(rowPtr[off_inc + 0] >> InputShift);
                                        ch1[dataOffset + i] = float(rowPtr[off_prev + CHU] >> InputShift);
                                        ch2[dataOffset + i] = float(rowPtr[off_prev + CHV] >> InputShift);
                                    }
                                    // Override 4: Y0 @ 1 -> new Y from 1; slot 0 is U, V, or Y2
                                    else if constexpr (CHY0 == 1 || CHY1 == 1) {
                                        ch0[dataOffset + i] = float(rowPtr[off_inc + 1] >> InputShift);
                                        if constexpr (CHU == 0) {
                                            ch1[dataOffset + i] = float(rowPtr[off_inc + 0] >> InputShift);
                                            ch2[dataOffset + i] = float(rowPtr[off_prev + CHV] >> InputShift);
                                        } else if constexpr (CHV == 0) {
                                            ch1[dataOffset + i] = float(rowPtr[off_prev + CHU] >> InputShift);
                                            ch2[dataOffset + i] = float(rowPtr[off_inc + 0] >> InputShift);
                                        } else {
                                            ch1[dataOffset + i] = float(rowPtr[off_prev + CHU] >> InputShift);
                                            ch2[dataOffset + i] = float(rowPtr[off_prev + CHV] >> InputShift);
                                        }
                                    }
                                    // Default: clone second pixel of last complete pair
                                    else {
                                        ch0[dataOffset + i] = float(rowPtr[off_prev + CHY1] >> InputShift);
                                        ch1[dataOffset + i] = float(rowPtr[off_prev + CHU] >> InputShift);
                                        ch2[dataOffset + i] = float(rowPtr[off_prev + CHV] >> InputShift);
                                    }
                                } else {
                                    ch0[dataOffset + i] = edgeY0;
                                    ch1[dataOffset + i] = edgeU;
                                    ch2[dataOffset + i] = edgeV;
                                }
                            }
                        } else {
                            ch0[dataOffset + i] = (i & 1) ? edgeY1 : edgeY0;
                            ch1[dataOffset + i] = edgeU;
                            ch2[dataOffset + i] = edgeV;
                        }
                    }
                }
            }

            template<typename T, int CHY0, int CHY1, int CHU, int CHV, int InputShift = 0,
                     typename CellDataType>
            __forceinline__ __device__ void safe_load_yuv_422_packed(const uint8_t** src, const size_t* stride,
                                                                     CellDataType& cell, int32_t nCellX, int32_t nCellY,
                                                                     int32_t imageWidth, int32_t imageHeight) {
                if (plane_is_T_aligned<T>(src[0], stride[0])) {
                    safe_load_yuv_422_packed_impl<T, CHY0, CHY1, CHU, CHV, InputShift, true>(
                        src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                } else {
                    safe_load_yuv_422_packed_impl<T, CHY0, CHY1, CHU, CHV, InputShift, false>(
                        src, stride, cell, nCellX, nCellY, imageWidth, imageHeight);
                }
            }

            // Helper: Save YUV 4:2:2 pixel pairs with boundary checking.
            // Writes cell columns [0, srcEnd) to consecutive pairs starting at basePixelX.
            // OutputShift: left-shifts the rounded sample after the (T) cast (see save_yuv_422_packed).
            //
            // The loop spans the compile-time cell width and moves the bounds into a
            // predicate, so every index into the cell is a constant. Iterating a runtime
            // range instead makes ch0[dataOffset + i] a runtime index, and a cell that is
            // indexed dynamically anywhere cannot live in registers - it goes to local
            // memory for the whole kernel, interior cells included, along with any fused
            // stage sharing the cell.
            template<typename T, bit_depth Depth, int CHY0, int CHY1, int CHU, int CHV, int cell_width,
                     int OutputShift = 0, bool Aligned = true>
            __forceinline__ __device__ void save_yuv422_row(uint8_t* rowData, const float* ch0, const float* ch1,
                                                            const float* ch2, int dataOffset, int32_t srcEnd,
                                                            int32_t basePixelX, bool clip) {
                // All 4:2:x formats require an even cell_width
                // nv12_family and v210_format assert the same thing
                static_assert((cell_width % 2) == 0, "4:2:2 packed formats require an even cell_width");

                constexpr int32_t number_of_elements_per_pair = 4;
#pragma pack(push, 1)
                struct PixelPair {
                    union {
                        T                         ch[4];
                        ForceAlign<4 * sizeof(T)> _align;
                    };
                };
#pragma pack(pop)

                // A pair is 4*sizeof(T) bytes and ForceAlign is what lets the compiler
                // write it as one wide store, so the row has to be that aligned. The
                // unaligned instantiation writes the elements separately instead; this
                // is the edge path, so the wide store is not what carries the traffic.
                const auto store_pair = [&](int32_t pairIdx, const PixelPair& pixel) {
                    if constexpr (Aligned) {
                        reinterpret_cast<PixelPair*>(rowData)[pairIdx] = pixel;
                    } else {
                        uint8_t* const q = rowData + (size_t)pairIdx * number_of_elements_per_pair * sizeof(T);
#pragma unroll
                        for (int e = 0; e < number_of_elements_per_pair; ++e) {
                            store_sample_at<T, false>(q + (size_t)e * sizeof(T), pixel.ch[e]);
                        }
                    }
                };
                const auto store_elem = [&](int32_t pairIdx, int element, T value) {
                    store_sample_at<T, Aligned>(
                        rowData + ((size_t)pairIdx * number_of_elements_per_pair + element) * sizeof(T), value);
                };

                // the right edge, if it falls within the cell, means that
                // the left portion of the cell is complete.  Loop is designed to unroll by 2
#pragma unroll
                for (int32_t i = 0; i < cell_width; i += 2) {
                    const int32_t pairIdx = (basePixelX + i) / 2;

                    if (i + 1 < srcEnd) {
                        // Whole pair: both pixels are inside the image.
                        const float y0    = ch0[dataOffset + i];
                        const float y1    = ch0[dataOffset + i + 1];
                        const float u_avg = (ch1[dataOffset + i] + ch1[dataOffset + i + 1]) * 0.5f;
                        const float v_avg = (ch2[dataOffset + i] + ch2[dataOffset + i + 1]) * 0.5f;

                        PixelPair pixel;
                        if (clip) {
                            pixel.ch[CHY0] = (T)((uint16_t)fclampf<Depth>(y0) << OutputShift);
                            pixel.ch[CHY1] = (T)((uint16_t)fclampf<Depth>(y1) << OutputShift);
                            pixel.ch[CHU]  = (T)((uint16_t)fclampf<Depth>(u_avg) << OutputShift);
                            pixel.ch[CHV]  = (T)((uint16_t)fclampf<Depth>(v_avg) << OutputShift);
                        } else {
                            pixel.ch[CHY0] = (T)((uint16_t)y0 << OutputShift);
                            pixel.ch[CHY1] = (T)((uint16_t)y1 << OutputShift);
                            pixel.ch[CHU]  = (T)((uint16_t)u_avg << OutputShift);
                            pixel.ch[CHV]  = (T)((uint16_t)v_avg << OutputShift);
                        }
                        store_pair(pairIdx, pixel);
                    } else if (i < srcEnd) {
                        // The odd tail: only the first pixel of this pair is in the image.
                        // This implies an odd image width, with a fractional cell straddling
                        // the right edge.
                        //
                        // Reaching here means srcEnd == i + 1. cell_width is even and i
                        // steps by 2, so srcEnd is odd and therefore below cell_width,
                        // which makes it imageWidth - basePixelX. So this pixel is always
                        // the image's last column and the width is always odd: the pair has
                        // room for only its first two elements, CHY0 and one chroma sample;
                        // the other two would land past the end of the row. Chroma comes
                        // from the single pixel rather than an average.
                        static_assert(CHY0 < 2 && (CHU < 2) != (CHV < 2),
                                      "the first two elements of a pair must be Y0 and one chroma sample");
                        constexpr int CHC = CHU < 2 ? CHU : CHV;
                        const float   y0  = ch0[dataOffset + i];
                        const float   c   = CHU < 2 ? ch1[dataOffset + i] : ch2[dataOffset + i];

                        if (clip) {
                            store_elem(pairIdx, CHY0, (T)((uint16_t)fclampf<Depth>(y0) << OutputShift));
                            store_elem(pairIdx, CHC, (T)((uint16_t)fclampf<Depth>(c) << OutputShift));
                        } else {
                            store_elem(pairIdx, CHY0, (T)((uint16_t)y0 << OutputShift));
                            store_elem(pairIdx, CHC, (T)((uint16_t)c << OutputShift));
                        }
                    }
                }
            }

            // The row loop lives here rather than in the caller so the alignment test
            // happens once per cell instead of once per row.
            template<typename T, bit_depth Depth, int CHY0, int CHY1, int CHU, int CHV, int cell_width,
                     int cell_height, int OutputShift, bool Aligned>
            __forceinline__ __device__ void save_yuv422_cell(uint8_t* dstPlane, const size_t dstStride,
                                                             const float* ch0, const float* ch1, const float* ch2,
                                                             int32_t srcEnd, int32_t basePixelX, int32_t basePixelY,
                                                             int32_t imageHeight, bool clip) {
#pragma unroll
                for (int32_t row = 0; row < cell_height; ++row) {
                    const int32_t pixelY = basePixelY + row;
                    if (pixelY >= 0 && pixelY < imageHeight) {
                        save_yuv422_row<T, Depth, CHY0, CHY1, CHU, CHV, cell_width, OutputShift, Aligned>(
                            dstPlane + pixelY * dstStride, ch0, ch1, ch2, row * cell_width, srcEnd, basePixelX, clip);
                    }
                }
            }

            //4:2:2 packed template - safe path save with boundary checking
            template<typename T, bit_depth Depth, int CHY0, int CHY1, int CHU, int CHV,
                     int OutputShift = 0, typename CellDataType>
            __forceinline__ __device__ void safe_save_yuv_422_packed(uint8_t** dst, const size_t* stride, bool clip,
                                                                     float alpha, const CellDataType& cell,
                                                                     uint32_t nCellX, uint32_t nCellY,
                                                                     int32_t imageWidth, int32_t imageHeight) {
                NPPDX_ASSERT_EXGEST_CELL(CellDataType);
                (void)alpha; // unused for YUV formats

                const float* ch0 = cell.channel_ptr(0); // Y channel
                const float* ch1 = cell.channel_ptr(1); // U channel
                const float* ch2 = cell.channel_ptr(2); // V channel

                constexpr int32_t cell_width  = CellDataType::cell_width;
                constexpr int32_t cell_height = CellDataType::cell_height;

                const int32_t basePixelX = nCellX * cell_width;
                const int32_t basePixelY = nCellY * cell_height;

#if USE_FAST_PATH
                // Fast path: entire cell within bounds, stride and base pointer aligned for PixelBlock writes
                constexpr size_t packed_align = (cell_width / 2) * 4 * sizeof(T);
                if (basePixelX >= 0 && basePixelX + cell_width - 1 < imageWidth && basePixelY >= 0 &&
                    basePixelY + cell_height - 1 < imageHeight && (stride[0] % packed_align) == 0 &&
                    (reinterpret_cast<uintptr_t>(dst[0]) % packed_align) == 0) {
                    save_yuv_422_packed<T, Depth, CHY0, CHY1, CHU, CHV, OutputShift>(dst, stride, clip, alpha, cell, nCellX, nCellY);
                    return;
                }
#endif

                // Valid cell columns are [0, srcEnd). There is no lower bound to compute:
                // nCellX is unsigned so basePixelX cannot be negative, and cells are
                // aligned to cell_width, so a cell never partially overlaps the left edge.
                // srcEnd <= 0 means the cell lies entirely right of the image.
                const int32_t srcEnd = nppdx_min(cell_width, imageWidth - basePixelX);

                if (srcEnd <= 0)
                    return; // No valid pixels to write

                uint8_t*     dstPlane  = dst[0];
                const size_t dstStride = stride[0];

                // A pair is the widest store the row loop makes, so the plane and the
                // stride settle it once for every row of the cell.
                constexpr size_t pair_bytes = 4 * sizeof(T);
                const bool       aligned = (reinterpret_cast<uintptr_t>(dstPlane) % pair_bytes) == 0 &&
                                     (dstStride % pair_bytes) == 0;

                if (aligned) {
                    save_yuv422_cell<T, Depth, CHY0, CHY1, CHU, CHV, cell_width, cell_height, OutputShift, true>(
                        dstPlane, dstStride, ch0, ch1, ch2, srcEnd, basePixelX, basePixelY, imageHeight, clip);
                } else {
                    save_yuv422_cell<T, Depth, CHY0, CHY1, CHU, CHV, cell_width, cell_height, OutputShift, false>(
                        dstPlane, dstStride, ch0, ch1, ch2, srcEnd, basePixelX, basePixelY, imageHeight, clip);
                }
            } //safe_save_yuv_422_packed

            // YUV422 Packed formats. They differ only in the sample type and depth, the positions of Y0, Y1,
            // U and V within a pixel pair, and the shift of a sample within its container.
            template<typename T, bit_depth Depth, int CHY0, int CHY1, int CHU, int CHV, int Shift = 0>
            struct yuv422_packed_backend {
                static constexpr bool is_implemented = true;

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_load(const uint8_t** src, const size_t* stride,
                                                                 CellDataType& cell, const int32_t nCellX,
                                                                 const int32_t nCellY, const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    safe_load_yuv_422_packed<T, CHY0, CHY1, CHU, CHV, Shift>(src, stride, cell, nCellX, nCellY,
                                                                             imageWidth, imageHeight);
                }

                template<typename CellDataType>
                __forceinline__ __device__ static void safe_save(uint8_t** dst, const size_t* stride, bool clip,
                                                                 float alpha, const CellDataType& cell,
                                                                 const int32_t nCellX, const int32_t nCellY,
                                                                 const uint32_t imageWidth,
                                                                 const uint32_t imageHeight) {
                    safe_save_yuv_422_packed<T, Depth, CHY0, CHY1, CHU, CHV, Shift>(
                        dst, stride, clip, alpha, cell, nCellX, nCellY, imageWidth, imageHeight);
                }
            };

            // Y210: Y0 U01 Y1 V01 in 16-bit words, 10-bit samples in bits [15:6]. The shift of 6 moves the
            // int<->float conversion into the generic helpers, so the cell holds canonical 10-bit values.
            template<>
            struct format_backend<packing_format::y210>
                : yuv422_packed_backend<uint16_t, bit_depth::bpp_10u, 0, 2, 1, 3, 6> {};
            // Y0 U01 Y1 V01
            template<>
            struct format_backend<packing_format::yuv2>
                : yuv422_packed_backend<uint8_t, bit_depth::bpp_8u, 0, 2, 1, 3> {};
            // U01 Y0 V01 Y1
            template<>
            struct format_backend<packing_format::uyvy>
                : yuv422_packed_backend<uint8_t, bit_depth::bpp_8u, 1, 3, 0, 2> {};
            // Y0 V01 Y1 U01
            template<>
            struct format_backend<packing_format::yvyu>
                : yuv422_packed_backend<uint8_t, bit_depth::bpp_8u, 0, 2, 3, 1> {};

        } // namespace backend
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_BACKEND_INGEST_EXGEST_YUV422_PACKED_FAMILY_HPP
