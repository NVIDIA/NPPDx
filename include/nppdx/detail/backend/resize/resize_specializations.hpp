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

#ifndef NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_SPECIALIZATIONS_HPP
#define NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_SPECIALIZATIONS_HPP

// Specialized resizes, with the same kernels, windows and normalization as the generic resize_2d_non_separable in
// resize_generic.hpp.
//
// output_cells: for a fixed J:K ratio, one thread per output cell of BX x BY output pixels, BX and BY multiples of K,
// so every output cell holds every phase and every weight is a compile-time constant. Format cells at any position
// (role) in their cell cluster read a padded footprint against a role-indexed weight table.
//
// scatter: J:1 band scatter.
//
// separable: product kernels by 1D passes. resize_two_pass stages vertical partials in a temp; resize_gather keeps them
// in registers.
//
// choose_resize_path picks among them.

#include "nppdx/detail/backend/constexpr_math.hpp"
#include "nppdx/detail/backend/resize/resize_common.hpp"
#include "nppdx/detail/database/thread_utils.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/operators/function.hpp"
#include "nppdx/utils.hpp"

#include <cstdint>

namespace nppdx::detail::backend::resize {

    // N floats of one row from p, which is aligned for V-wide loads.
    template<int V, int N>
    __device__ __forceinline__ void load_row(const float* p, float (&v)[N]) {
        static_assert(N % V == 0, "whole vectors");
        if constexpr (V == 4) {
            const float4* q = reinterpret_cast<const float4*>(p);
#pragma unroll
            for (int n = 0; n < N / 4; ++n) {
                const float4 a = q[n];
                v[4 * n]       = a.x;
                v[4 * n + 1]   = a.y;
                v[4 * n + 2]   = a.z;
                v[4 * n + 3]   = a.w;
            }
        } else if constexpr (V == 2) {
            const float2* q = reinterpret_cast<const float2*>(p);
#pragma unroll
            for (int n = 0; n < N / 2; ++n) {
                const float2 a = q[n];
                v[2 * n]       = a.x;
                v[2 * n + 1]   = a.y;
            }
        } else {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                v[n] = p[n];
            }
        }
    }

} // namespace nppdx::detail::backend::resize

namespace nppdx::detail::backend::resize::output_cells {

    // Output pixels per thread on each axis, multiples of K. The listed ratios without one (3:1, 3:4, 4:3) take the
    // scatter or the role table.
    NPPDX_DECL_CIHD simple_optional<int2> output_cell_shape(uint J, uint K) {
        if (!has_compile_time_weights(J, K)) {
            return simple_nullopt;
        }
        // 1:2: 2 phases per axis. 4x4 rather than 2x2 so neighboring outputs share more of each shared-memory read.
        if (J == 1 && K == 2) {
            return int2::uniform(4);
        }
        if (J == 1 && K == 3) {
            return int2::uniform(3);
        }
        if (J == 1 && K == 4) {
            return int2::uniform(4);
        }
        // 2:1: a single phase. Nearest reads source 2 * out + 1 (the tie rounds up), so its window starts one pixel
        // inside the output cell.
        if (J == 2 && K == 1) {
            return int2::uniform(2);
        }
        if (J == 2 && K == 3) {
            return int2::uniform(3);
        }
        if (J == 3 && K == 2) {
            return int2::uniform(2);
        }
        if (J == 4 && K == 1) {
            return int2::uniform(1);
        }
        return simple_nullopt;
    }

    // Output cells in an output tile of `out` pixels; 0 unless the tile is whole output cells.
    NPPDX_DECL_CIHD int output_cell_count(uint J, uint K, int2 out) {
        const simple_optional<int2> shape = output_cell_shape(J, K);
        if (!shape.has_value() || !(out % *shape).is_zero()) {
            return 0;
        }
        const int2 n = out / *shape;
        return n.x * n.y;
    }

    // The output tile is whole output cells and the input storage covers their windows. Any thread count.
    NPPDX_DECL_CIHD bool fits(ResizeData r, int2 in, int2 out, int2 offset, int2 max_lead = int2::zero()) {
        return output_cell_count(r.input_samples, r.output_samples, out) > 0 &&
               covers_windows(r, in, offset, out, max_lead);
    }

    // Unnormalized weight of source s for output o; zero outside the output's window.
    NPPDX_DECL_CIHD double raw_weight(ResizeData r, int2 o, int2 s) {
        const int2 w0 = {window_start(r, o.x), window_start(r, o.y)};
        if (any(s < w0) || any(s >= w0 + int2::uniform(taps(r)))) {
            return 0.0;
        }
        const double scale = kernel_scale(r.input_samples, r.output_samples);
        const double dx    = source_position(o.x, r.input_samples, r.output_samples) - s.x;
        const double dy    = source_position(o.y, r.input_samples, r.output_samples) - s.y;
        if (r.method == interpolation_method::lanczos3) {
            return constexpr_math::lanczos3(static_cast<float>(constexpr_math::sqrt(dx * dx + dy * dy) * scale));
        }
        return static_cast<double>(kernel_1d(r.method, static_cast<float>(dx * scale))) *
               kernel_1d(r.method, static_cast<float>(dy * scale));
    }

    // w[py][px][ty][tx]: output (OX + px, OY + py) against footprint source (tx, ty), which is source
    // (window_start(OX) + tx, window_start(OY) + ty).
    template<uint J, uint K, interpolation_method Method, int BX, int BY, int OX = 0, int OY = 0>
    struct output_cell_weights {
        float w[BY][BX][footprint(ResizeData {J, K, Method}, BY, OY)][footprint(ResizeData {J, K, Method}, BX, OX)];
    };

    template<uint J, uint K, interpolation_method Method, int BX, int BY, int OX = 0, int OY = 0>
    constexpr output_cell_weights<J, K, Method, BX, BY, OX, OY> make_output_cell_weights() {
        constexpr ResizeData rd = {J, K, Method};
        constexpr int2       f  = {footprint(rd, BX, OX), footprint(rd, BY, OY)};
        constexpr int2       s0 = {window_start(rd, OX), window_start(rd, OY)};
        output_cell_weights<J, K, Method, BX, BY, OX, OY> b {};
        for (int py = 0; py < BY; ++py)
            for (int px = 0; px < BX; ++px) {
                const int2 o   = {OX + px, OY + py};
                double     sum = 0.0;
                for (int ty = 0; ty < f.y; ++ty)
                    for (int tx = 0; tx < f.x; ++tx)
                        sum += raw_weight(rd, o, s0 + int2 {tx, ty});
                for (int ty = 0; ty < f.y; ++ty)
                    for (int tx = 0; tx < f.x; ++tx)
                        b.w[py][px][ty][tx] = static_cast<float>(raw_weight(rd, o, s0 + int2 {tx, ty}) / sum);
            }
        return b;
    }

    // Outputs (OX + px, OY + py) of a BX x BY output cell from footprint origin src, the input storage index of
    // source (window_start(OX), window_start(OY)); rows are InW apart. store_fn(c, px, py, value) receives each
    // output.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int BX, int BY, int OX, int OY, int InW,
             typename InputTileStorageType, typename StoreFn>
    __device__ __forceinline__ void gather_output_cell(const InputTileStorageType& input, int src,
                                                       StoreFn&& store_fn) {
        constexpr ResizeData rd = {J, K, Method};
        constexpr int        t  = taps(rd);
        constexpr int        fx = footprint(rd, BX, OX);
        constexpr int        fy = footprint(rd, BY, OY);
        [[maybe_unused]] constexpr output_cell_weights<J, K, Method, BX, BY, OX, OY> W =
            make_output_cell_weights<J, K, Method, BX, BY, OX, OY>();

        float acc[NumChannels][BY][BX] = {};
#pragma unroll
        for (int ty = 0; ty < fy; ++ty) {
            float v[NumChannels][fx];
#pragma unroll
            for (uint c = 0; c < NumChannels; ++c) {
                const float* row = input.channel(c).ptr() + src + ty * InW;
#pragma unroll
                for (int tx = 0; tx < fx; ++tx) {
                    v[c][tx] = row[tx];
                }
            }
#pragma unroll
            for (int py = 0; py < BY; ++py) {
                const int y0 = window_offset(rd, py, OY);
                if (ty < y0 || ty >= y0 + t) {
                    continue;
                }
#pragma unroll
                for (int px = 0; px < BX; ++px) {
                    const int x0 = window_offset(rd, px, OX);
#pragma unroll
                    for (int tx = x0; tx < x0 + t; ++tx) {
#pragma unroll
                        for (uint c = 0; c < NumChannels; ++c) {
                            // Only the radial window has taps of exactly zero weight to skip.
                            if constexpr (t == 1) {
                                acc[c][py][px] = v[c][tx];
                            } else if constexpr (Method != interpolation_method::lanczos3) {
                                acc[c][py][px] = fmaf(W.w[py][px][ty][tx], v[c][tx], acc[c][py][px]);
                            } else if (W.w[py][px][ty][tx] != 0.0f) {
                                acc[c][py][px] = fmaf(W.w[py][px][ty][tx], v[c][tx], acc[c][py][px]);
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (uint c = 0; c < NumChannels; ++c) {
#pragma unroll
            for (int py = 0; py < BY; ++py) {
#pragma unroll
                for (int px = 0; px < BX; ++px) {
                    store_fn(c, px, py, acc[c][py][px]);
                }
            }
        }
    }

    // Format cells of n outputs along an axis whose cell cluster holds `roles` cells. Every role reads one padded
    // footprint from the window start of its first output; padded_footprint is the widest role footprint.
    NPPDX_DECL_CIHD int padded_footprint(ResizeData r, int n, int roles) {
        int f = 0;
        for (int role = 0; role < roles; ++role) {
            const int g = footprint(r, n, role * n);
            f           = g > f ? g : f;
        }
        return f;
    }

    // Last padded footprint start that still ends inside the source the cluster's own windows read, so padding reads
    // nothing the tile's halo does not already cover.
    NPPDX_DECL_CIHD int padded_start_limit(ResizeData r, int n, int roles) {
        int reach = 0;
        for (int role = 0; role < roles; ++role) {
            const int e = window_start(r, role * n + n - 1) + taps(r);
            reach       = role == 0 || e > reach ? e : reach;
        }
        return reach - padded_footprint(r, n, roles);
    }

    // Source index of a role's padded footprint origin, relative to the cluster's source origin.
    NPPDX_DECL_CIHD int padded_start(ResizeData r, int n, int roles, int role) {
        const int limit = padded_start_limit(r, n, roles);
        const int s     = window_start(r, role * n);
        return s < limit ? s : limit;
    }

    template<int N>
    struct role_window_bounds {
        int begin[N];
        int end[N];
    };

    // First and one-past-last padded footprint index that output p of an N-wide cell, in any role, reads. Kernels
    // must read it through a constexpr local: nvcc leaves the footprint loops rolled if the skip tests do not fold.
    template<int N>
    NPPDX_DECL_CIHD role_window_bounds<N> role_windows(ResizeData r, int roles) {
        role_window_bounds<N> b {};
        for (int p = 0; p < N; ++p) {
            for (int role = 0; role < roles; ++role) {
                const int s = window_start(r, role * N + p) - padded_start(r, N, roles, role);
                const int e = s + taps(r);
                b.begin[p]  = role == 0 || s < b.begin[p] ? s : b.begin[p];
                b.end[p]    = e > b.end[p] ? e : b.end[p];
            }
        }
        return b;
    }

    template<int CX>
    struct alignas(CX % 4 == 0 ? 16 : (CX % 2 == 0 ? 8 : 4)) cell_row_weights {
        float w[CX];
    };

    // w[py][ty][tx][role].w[px]: output (px, py) of a CX x CY cell at role (role % RX, role / RX) of its cell cluster,
    // against padded footprint source (tx, ty). Zero where the output's window does not reach. Role-minor, so cells
    // of different roles read neighboring weights.
    template<uint J, uint K, interpolation_method Method, int CX, int CY, int RX, int RY>
    struct role_weights {
        static constexpr int fx = padded_footprint(ResizeData {J, K, Method}, CX, RX);
        static constexpr int fy = padded_footprint(ResizeData {J, K, Method}, CY, RY);
        cell_row_weights<CX> w[CY][fy][fx][RX * RY];
    };

    template<uint J, uint K, interpolation_method Method, int CX, int CY, int RX, int RY>
    constexpr role_weights<J, K, Method, CX, CY, RX, RY> make_role_weights() {
        using table              = role_weights<J, K, Method, CX, CY, RX, RY>;
        constexpr ResizeData rd  = {J, K, Method};
        constexpr int        fx  = table::fx;
        constexpr int        fy  = table::fy;
        constexpr int        t   = taps(rd);
        constexpr int        k   = static_cast<int>(K);
        // An output's window weights depend only on its phase (o mod K), since window_start(o + K) is
        // window_start(o) + J. Evaluating the kernel once per phase pair keeps the table within the compilers'
        // constexpr step limits.
        double phase[k][k][t][t] = {};
        for (int qy = 0; qy < k; ++qy)
            for (int qx = 0; qx < k; ++qx) {
                const int2 o   = {qx, qy};
                const int2 w0  = {window_start(rd, qx), window_start(rd, qy)};
                double     sum = 0.0;
                for (int ty = 0; ty < t; ++ty)
                    for (int tx = 0; tx < t; ++tx) {
                        phase[qy][qx][ty][tx] = raw_weight(rd, o, w0 + int2 {tx, ty});
                        sum += phase[qy][qx][ty][tx];
                    }
                for (int ty = 0; ty < t; ++ty)
                    for (int tx = 0; tx < t; ++tx) phase[qy][qx][ty][tx] /= sum;
            }
        table b {};
        for (int role = 0; role < RX * RY; ++role) {
            const int ox = role % RX * CX;
            const int oy = role / RX * CY;
            const int sx = padded_start(rd, CX, RX, role % RX);
            const int sy = padded_start(rd, CY, RY, role / RX);
            for (int py = 0; py < CY; ++py)
                for (int px = 0; px < CX; ++px) {
                    const int rx = sx - window_start(rd, ox + px);
                    const int ry = sy - window_start(rd, oy + py);
                    for (int ty = 0; ty < fy; ++ty)
                        for (int tx = 0; tx < fx; ++tx) {
                            const int  wx = rx + tx;
                            const int  wy = ry + ty;
                            const bool in = wx >= 0 && wx < t && wy >= 0 && wy < t;
                            b.w[py][ty][tx][role].w[px] =
                                in ? static_cast<float>(phase[(oy + py) % k][(ox + px) % k][wy][wx]) : 0.0f;
                        }
                }
        }
        return b;
    }

    // The host never reads the table, so only the device pass evaluates its initializer.
    template<uint J, uint K, interpolation_method Method, int CX, int CY, int RX, int RY>
    __device__ role_weights<J, K, Method, CX, CY, RX, RY> role_weight_table =
#ifdef __CUDA_ARCH__
        make_role_weights<J, K, Method, CX, CY, RX, RY>();
#else
        {};
#endif

    // Outputs of a CX x CY cell at the given role from its padded footprint origin src, the input storage index of
    // source (padded_start(role % RX), padded_start(role / RX)) past the cluster's source origin; rows are InW apart.
    // store_fn(c, px, py, value) receives each output of channels FirstChannel .. FirstChannel + NumChannels - 1.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int CX, int CY, int RX, int RY, int InW,
             uint FirstChannel = 0, typename InputTileStorageType, typename StoreFn>
    __device__ __forceinline__ void gather_role_cell(const InputTileStorageType& input, int src, int role,
                                                     StoreFn&& store_fn) {
        using table             = role_weights<J, K, Method, CX, CY, RX, RY>;
        constexpr ResizeData rd = {J, K, Method};
        constexpr int        fx = table::fx;
        constexpr int        fy = table::fy;
        constexpr auto       win_x = role_windows<CX>(rd, RX);
        constexpr auto       win_y = role_windows<CY>(rd, RY);
        const auto&          W     = role_weight_table<J, K, Method, CX, CY, RX, RY>;

        float acc[NumChannels][CY][CX] = {};
#pragma unroll
        for (int ty = 0; ty < fy; ++ty) {
            float v[NumChannels][fx];
#pragma unroll
            for (uint c = 0; c < NumChannels; ++c) {
                const float* row = input.channel(FirstChannel + c).ptr() + src + ty * InW;
#pragma unroll
                for (int tx = 0; tx < fx; ++tx) {
                    v[c][tx] = row[tx];
                }
            }
#pragma unroll
            for (int py = 0; py < CY; ++py) {
                if (ty < win_y.begin[py] || ty >= win_y.end[py]) {
                    continue;
                }
#pragma unroll
                for (int tx = 0; tx < fx; ++tx) {
                    const cell_row_weights<CX> w = W.w[py][ty][tx][role];
#pragma unroll
                    for (int px = 0; px < CX; ++px) {
                        if (tx < win_x.begin[px] || tx >= win_x.end[px]) {
                            continue;
                        }
#pragma unroll
                        for (uint c = 0; c < NumChannels; ++c) {
                            acc[c][py][px] = fmaf(w.w[px], v[c][tx], acc[c][py][px]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (uint c = 0; c < NumChannels; ++c) {
#pragma unroll
            for (int py = 0; py < CY; ++py) {
#pragma unroll
                for (int px = 0; px < CX; ++px) {
                    store_fn(FirstChannel + c, px, py, acc[c][py][px]);
                }
            }
        }
    }

    // OffX, OffY: position of the tile's first source pixel in the input storage (the memory halo's left, top).
    // cluster_lead: distance from there to the first cell cluster of a shingled tile; the storage must cover OffX,
    // OffY plus the largest lead.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void resize_output_cells(const InputTileStorageType& input,
                                                        OutputTileStorageType& output,
                                                        const int2             cluster_lead = int2::zero()) {
        constexpr ResizeData rd  = {J, K, Method};
        constexpr int2       in  = {InputTileStorageType::ChannelSliceType::width,
                                    InputTileStorageType::ChannelSliceType::height};
        constexpr int2       out = {OutputTileStorageType::ChannelSliceType::width,
                                    OutputTileStorageType::ChannelSliceType::height};
        static_assert(fits(rd, in, out, int2 {OffX, OffY}),
                      "output cell resize: the output tile must be whole output cells, and the input storage must "
                      "cover the filter's halo");
        constexpr int BX = output_cell_shape(J, K).value().x;
        constexpr int BY = output_cell_shape(J, K).value().y;
        static_assert(BX % static_cast<int>(K) == 0 && BY % static_cast<int>(K) == 0,
                      "output cell resize: the shape must be a multiple of K so every output cell holds every phase");
        constexpr int2 stride = {step(rd, BX), step(rd, BY)};
        constexpr int2 origin = int2 {OffX, OffY} + int2::uniform(window_start(rd, 0));
        constexpr uint cols   = uint(out.x / BX);
        constexpr uint cells  = uint(output_cell_count(J, K, out));

        for (uint u = thread_utils::get_local_id(); u < cells; u += thread_utils::get_thread_count()) {
            const int2 idx = {int(u % cols), int(u / cols)};
            const int2 s   = origin + cluster_lead + idx * stride;
            gather_output_cell<J, K, Method, NumChannels, BX, BY, 0, 0, in.x>(
                input, s.y * in.x + s.x, [&](uint c, int px, int py, float value) {
                    output.channel(c)(BY * idx.y + py, BX * idx.x + px) = value;
                });
        }
    }

} // namespace nppdx::detail::backend::resize::output_cells

// J:1 downscale by band scatter, with the output cells' normalized weights.
//
// Output row y's window is lambda (taps) rows starting at source row ws0 + J * y. lambda is a multiple of J, so the
// window is NB = lambda / J bands of J rows, and band b feeds outputs b - NB + 1 .. b. A unit is one output column
// of one band: it reads the band once and adds NB partial sums into the zeroed output tile. The partials are added
// one offset k at a time across the block, so no two units add to the same output at once and the sum order is
// fixed: the output is the same on every run and at every thread count.
//
// Mirror fold: the weights satisfy w[k][i][t] = w[k][i][lambda-1-t] and w[k][i][t] = w[NB-1-k][J-1-i][t]. When
// make_weights verifies both exactly, a unit sums mirrored taps and rows first:
//   S = sum p * (P_i + P_{J-1-i}),  D = sum m * (P_i - P_{J-1-i}),  acc[k] = S + D,  acc[NB-1-k] = S - D
// with P_i[t] = x_i[t] + x_i[lambda-1-t].
//
// J:1 product kernels can instead scatter each band row's horizontal 1D sum into the band's NB outputs with the
// vertical 1D weights, added in the same order.

namespace nppdx::detail::backend::resize::scatter {

    NPPDX_DECL_CIHD bool applicable(ResizeData r) {
        const int t = taps(r);
        return r.output_samples == 1 && r.input_samples > 1 && t > 1 && t % static_cast<int>(r.input_samples) == 0;
    }

    struct band_geometry {
        int j;      // rows per band
        int lambda; // taps per output, per axis
        int NB;     // bands per output window
        int ws0;    // first source row of output 0's window
        // Folded halves, at least 1 so the arrays exist when the fold is off.
        int HB; // half of the bands
        int HJ; // half of the rows in a band
        int HT; // half of the taps
    };

    NPPDX_DECL_CIHD band_geometry geometry(uint J, interpolation_method method) {
        const ResizeData rd     = {J, 1, method};
        const int        j      = static_cast<int>(J);
        const int        lambda = taps(rd);
        const int        NB     = lambda / j;
        return {j, lambda, NB, window_start(rd, 0), NB / 2 > 0 ? NB / 2 : 1, j / 2 > 0 ? j / 2 : 1,
                lambda / 2 > 0 ? lambda / 2 : 1};
    }

    NPPDX_DECL_CIHD bool fits(ResizeData r, int2 in, int2 out, int2 offset, int2 max_lead = int2::zero()) {
        return applicable(r) && covers_windows(r, in, offset, out, max_lead);
    }

    NPPDX_DECL_CIHD bool beats_output_cells(ResizeData r) {
        return r.input_samples >= 4 && r.method != interpolation_method::bilinear;
    }

    NPPDX_DECL_CIHD bool product_applicable(ResizeData r) {
        return applicable(r) && r.method != interpolation_method::lanczos3;
    }

    NPPDX_DECL_CIHD bool product_beats_gather(ResizeData r) {
        return product_applicable(r) &&
               ((r.input_samples == 3 && r.method == interpolation_method::bilinear) ||
                (r.input_samples == 4 && r.method == interpolation_method::bicubic));
    }

    // w[k][i][t]: band row i, tap t, for the output k bands before the band. p and m are the folded halves, valid
    // when mirrored.
    template<uint J, interpolation_method Method>
    struct weights {
        float w[geometry(J, Method).NB][geometry(J, Method).j][geometry(J, Method).lambda];
        float p[geometry(J, Method).HB][geometry(J, Method).HJ][geometry(J, Method).HT];
        float m[geometry(J, Method).HB][geometry(J, Method).HJ][geometry(J, Method).HT];
        bool  mirrored;
    };

    template<uint J, interpolation_method Method>
    constexpr weights<J, Method> make_weights() {
        constexpr band_geometry G = geometry(J, Method);
        constexpr output_cells::output_cell_weights<J, 1, Method, 1, 1> B =
            output_cells::make_output_cell_weights<J, 1, Method, 1, 1>();
        weights<J, Method> r {};
        for (int k = 0; k < G.NB; ++k)
            for (int i = 0; i < G.j; ++i)
                for (int t = 0; t < G.lambda; ++t)
                    r.w[k][i][t] = B.w[0][0][G.j * k + i][t];
        bool mirrored = G.j % 2 == 0 && G.NB % 2 == 0 && G.lambda % 2 == 0;
        for (int k = 0; k < G.NB && mirrored; ++k)
            for (int i = 0; i < G.j; ++i)
                for (int t = 0; t < G.lambda; ++t)
                    mirrored = mirrored && r.w[k][i][t] == r.w[k][i][G.lambda - 1 - t] &&
                               r.w[k][i][t] == r.w[G.NB - 1 - k][G.j - 1 - i][t];
        r.mirrored = mirrored;
        if (mirrored) {
            for (int k = 0; k < G.NB / 2; ++k)
                for (int i = 0; i < G.j / 2; ++i)
                    for (int t = 0; t < G.lambda / 2; ++t) {
                        r.p[k][i][t] = 0.5f * (r.w[k][i][t] + r.w[k][G.j - 1 - i][t]);
                        r.m[k][i][t] = 0.5f * (r.w[k][i][t] - r.w[k][G.j - 1 - i][t]);
                    }
        }
        return r;
    }

    // Floats per load of a band row: 4 or 2 when whole rows and the aligned-down windows stay inside the row, else 1.
    NPPDX_DECL_CIHD int band_vec(uint J, interpolation_method method, int in_w, int out_w, int off_x) {
        const band_geometry G    = geometry(J, method);
        const int           V    = G.j % 4 == 0 ? 4 : (G.j % 2 == 0 ? 2 : 1);
        const int           x0   = off_x + G.ws0;
        const int           mis  = x0 % V;
        const int           span = (mis + G.lambda + V - 1) / V * V;
        return V > 1 && in_w % V == 0 && x0 - mis + G.j * (out_w - 1) + span <= in_w ? V : 1;
    }

    // V-wide loads also need this tile's lead and every channel's data aligned to V floats.
    template<int V, uint NumChannels, typename InputTileStorageType>
    __device__ __forceinline__ bool band_vec_aligned(const InputTileStorageType& input, int2 cluster_lead) {
        bool aligned = cluster_lead.x % V == 0;
#pragma unroll
        for (uint c = 0; c < NumChannels; ++c) {
            aligned = aligned && reinterpret_cast<std::uintptr_t>(input.channel(c).ptr()) % (4 * V) == 0;
        }
        return aligned;
    }

    // Zeroes the output tile, then a block-wide barrier.
    template<uint NumChannels, typename OutputTileStorageType>
    __device__ __forceinline__ void zero_fill(OutputTileStorageType& output) {
        constexpr int n = OutputTileStorageType::ChannelSliceType::width * OutputTileStorageType::ChannelSliceType::height;
#pragma unroll
        for (uint c = 0; c < NumChannels; ++c) {
            for (int e = int(thread_utils::get_local_id()); e < n; e += int(thread_utils::get_thread_count())) {
                output.channel(c)[e] = 0.0f;
            }
        }
        __syncthreads();
    }

    // One band of one channel into acc[NB]. base points Mis floats before tap 0 of band row 0; rows are InW apart.
    template<uint J, interpolation_method Method, int V, int Mis, int InW>
    __device__ __forceinline__ void band(const float* base, float (&acc)[geometry(J, Method).NB]) {
        constexpr band_geometry      G = geometry(J, Method);
        constexpr int                N = (Mis + G.lambda + V - 1) / V * V;
        constexpr weights<J, Method> W = make_weights<J, Method>();
        // Only the radial window has taps of exactly zero weight to skip.
        constexpr bool               radial = Method == interpolation_method::lanczos3;
        if constexpr (W.mirrored) {
            float S[G.HB] = {};
            float D[G.HB] = {};
#pragma unroll
            for (int i = 0; i < G.j / 2; ++i) {
                float sum[G.HT];
                float dif[G.HT];
                {
                    float v[N];
                    float a[G.HT];
                    load_row<V>(base + i * InW, v);
#pragma unroll
                    for (int t = 0; t < G.lambda / 2; ++t) {
                        a[t] = v[Mis + t] + v[Mis + G.lambda - 1 - t];
                    }
                    load_row<V>(base + (G.j - 1 - i) * InW, v);
#pragma unroll
                    for (int t = 0; t < G.lambda / 2; ++t) {
                        const float b = v[Mis + t] + v[Mis + G.lambda - 1 - t];
                        sum[t]        = a[t] + b;
                        dif[t]        = a[t] - b;
                    }
                }
#pragma unroll
                for (int t = 0; t < G.lambda / 2; ++t) {
#pragma unroll
                    for (int k = 0; k < G.NB / 2; ++k) {
                        if (!radial || W.p[k][i][t] != 0.0f) {
                            S[k] = fmaf(W.p[k][i][t], sum[t], S[k]);
                        }
                        if (!radial || W.m[k][i][t] != 0.0f) {
                            D[k] = fmaf(W.m[k][i][t], dif[t], D[k]);
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < G.NB / 2; ++k) {
                acc[k]            = S[k] + D[k];
                acc[G.NB - 1 - k] = S[k] - D[k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < G.NB; ++k) {
                acc[k] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < G.j; ++i) {
                float v[N];
                load_row<V>(base + i * InW, v);
#pragma unroll
                for (int k = 0; k < G.NB; ++k) {
#pragma unroll
                    for (int t = 0; t < G.lambda; ++t) {
                        if (!radial || W.w[k][i][t] != 0.0f) {
                            acc[k] = fmaf(W.w[k][i][t], v[Mis + t], acc[k]);
                        }
                    }
                }
            }
        }
    }

    // A unit is one output column of one band, every channel. Units run in batches of the block's threads; each
    // batch adds its partials one offset k at a time, so every output sums its bands in order.
    template<uint J, interpolation_method Method, uint NumChannels, int OffX, int OffY, int V,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void scatter_units(const InputTileStorageType& input, OutputTileStorageType& output,
                                                  int2 cluster_lead) {
        constexpr band_geometry G       = geometry(J, Method);
        constexpr int           in_w    = InputTileStorageType::ChannelSliceType::width;
        constexpr int           out_w   = OutputTileStorageType::ChannelSliceType::width;
        constexpr int           out_h   = OutputTileStorageType::ChannelSliceType::height;
        constexpr int           x0      = OffX + G.ws0;
        constexpr int           mis     = x0 % V;
        constexpr int           units   = out_w * (out_h + G.NB - 1);
        const int               tid     = int(thread_utils::get_local_id());
        const int               threads = int(thread_utils::get_thread_count());

        // Every partial is computed even when its output row is outside the tile: a validity branch around the
        // tap loop serializes the accumulator chains.
        for (int base = 0; base < units; base += threads) {
            const int  u    = base + tid;
            const bool live = u < units;
            const int  ox   = live ? u % out_w : 0;
            const int  b    = live ? u / out_w : 0;
            const int  src  = (OffY + cluster_lead.y + G.ws0 + G.j * b) * in_w + (x0 + cluster_lead.x - mis + G.j * ox);
            float      acc[NumChannels][G.NB];
            if (live) {
#pragma unroll
                for (uint c = 0; c < NumChannels; ++c) {
                    band<J, Method, V, mis, in_w>(input.channel(c).ptr() + src, acc[c]);
                }
            }
#pragma unroll
            for (int k = 0; k < G.NB; ++k) {
                const int oy = b - k;
                if (live && oy >= 0 && oy < out_h) {
#pragma unroll
                    for (uint c = 0; c < NumChannels; ++c) {
                        output.channel(c)(oy, ox) += acc[c][k];
                    }
                }
                __syncthreads();
            }
        }
    }

    // OffX, OffY: position of the tile's first source pixel in the input storage (the memory halo's left, top).
    // cluster_lead: as for output_cells::resize_output_cells. Ends with a block-wide barrier.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void resize_scatter(const InputTileStorageType& input, OutputTileStorageType& output,
                                                   const int2 cluster_lead = int2::zero()) {
        constexpr int2 in  = {InputTileStorageType::ChannelSliceType::width,
                              InputTileStorageType::ChannelSliceType::height};
        constexpr int2 out = {OutputTileStorageType::ChannelSliceType::width,
                              OutputTileStorageType::ChannelSliceType::height};
        static_assert(fits({J, K, Method}, in, out, int2 {OffX, OffY}),
                      "scatter resize: J:1 multi-tap only, and the input storage must cover the filter's halo");

        zero_fill<NumChannels>(output);
        constexpr int V = band_vec(J, Method, in.x, out.x, OffX);
        if (V == 1 || band_vec_aligned<V, NumChannels>(input, cluster_lead)) {
            scatter_units<J, Method, NumChannels, OffX, OffY, V>(input, output, cluster_lead);
        } else {
            scatter_units<J, Method, NumChannels, OffX, OffY, 1>(input, output, cluster_lead);
        }
    }

} // namespace nppdx::detail::backend::resize::scatter

// Separable resizes for product kernels. A unit is G consecutive outputs along an axis, G a multiple of K, so every
// unit has the same window offsets and compile-time weights. The 1D weights are normalized per output, so their
// product is the output cells' 2D weight and the paths differ only in fp32 rounding.

namespace nppdx::detail::backend::resize::separable {

    NPPDX_DECL_CIHD bool applicable(ResizeData r) {
        return get_resize_pass_plan(r) == resize_pass_plan::two_pass && taps(r) > 1;
    }

    // Outputs per unit along an axis of n outputs: K times 4, 2 or 1, the first that divides n with a footprint of
    // at most 48 source pixels; 0 if none does.
    NPPDX_DECL_CIHD int unit(ResizeData r, int n) {
        for (int m = 4; m >= 1; m /= 2) {
            const int g = static_cast<int>(r.output_samples) * m;
            if (n % g == 0 && footprint(r, g) <= 48) {
                return g;
            }
        }
        return 0;
    }

    // w[p][i]: output p of a unit against tap i of its window.
    template<uint J, uint K, interpolation_method Method, int G>
    struct weights {
        float w[G][taps(ResizeData {J, K, Method})];
    };

    template<uint J, uint K, interpolation_method Method, int G>
    constexpr weights<J, K, Method, G> make_weights() {
        weights<J, K, Method, G> r {};
        for (int p = 0; p < G; ++p) {
            window_weights({J, K, Method}, p, r.w[p]);
        }
        return r;
    }

    // Both units divide the output tile, the input storage covers every window, and the temp holds out.y rows of
    // every input column.
    NPPDX_DECL_CIHD bool fits(ResizeData r, int2 in, int2 out, int2 offset, int2 temp) {
        return applicable(r) && unit(r, out.x) > 0 && unit(r, out.y) > 0 && covers_windows(r, in, offset, out) &&
               temp.x >= in.x && temp.y >= out.y;
    }

    // Channel c's data, by compile-time-indexed selects rather than a runtime index into the slice array.
    template<uint NumChannels, typename TileStorageType>
    __device__ __forceinline__ auto channel_ptr(TileStorageType& storage, uint c) {
        auto p = storage.channel(0u).ptr();
#pragma unroll
        for (uint i = 1; i < NumChannels; ++i) {
            if (c == i) {
                p = storage.channel(i).ptr();
            }
        }
        return p;
    }

    // w[i][role].w[p]: output p of a cell of B outputs along an axis, at the given role of its cell cluster, against
    // padded footprint source i (output_cells::padded_start). Zero where the output's window does not reach.
    template<uint J, uint K, interpolation_method Method, int B, int R>
    struct role_weights_1d {
        static constexpr int                   f = output_cells::padded_footprint(ResizeData {J, K, Method}, B, R);
        output_cells::cell_row_weights<B> w[f][R];
    };

    template<uint J, uint K, interpolation_method Method, int B, int R>
    constexpr role_weights_1d<J, K, Method, B, R> make_role_weights_1d() {
        constexpr ResizeData rd = {J, K, Method};
        constexpr int        t  = taps(rd);
        constexpr int        f  = role_weights_1d<J, K, Method, B, R>::f;
        role_weights_1d<J, K, Method, B, R> r {};
        for (int role = 0; role < R; ++role) {
            const int s = output_cells::padded_start(rd, B, R, role);
            for (int p = 0; p < B; ++p) {
                const int o  = role * B + p;
                const int s0 = window_start(rd, o) - s;
                float     w[t] {};
                window_weights(rd, o, w);
                for (int i = 0; i < f; ++i) {
                    r.w[i][role].w[p] = i >= s0 && i < s0 + t ? w[i - s0] : 0.0f;
                }
            }
        }
        return r;
    }

    // The host never reads the table, so only the device pass evaluates its initializer.
    template<uint J, uint K, interpolation_method Method, int B, int R>
    __device__ role_weights_1d<J, K, Method, B, R> role_weight_table_1d =
#ifdef __CUDA_ARCH__
        make_role_weights_1d<J, K, Method, B, R>();
#else
        {};
#endif

    // output_cells::gather_role_cell for a product kernel: per padded footprint row, the cell's CX horizontal 1D sums,
    // folded into the accumulators with the vertical 1D weights. src as for output_cells::gather_role_cell.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int CX, int CY, int RX, int RY, int InW,
             typename InputTileStorageType, typename StoreFn>
    __device__ __forceinline__ void gather_role_cell(const InputTileStorageType& input, int src, int rx, int ry,
                                                     StoreFn&& store_fn) {
        constexpr ResizeData rd = {J, K, Method};
        constexpr int        fx = role_weights_1d<J, K, Method, CX, RX>::f;
        constexpr int        fy = role_weights_1d<J, K, Method, CY, RY>::f;
        const auto&          WX = role_weight_table_1d<J, K, Method, CX, RX>;
        const auto&          WY = role_weight_table_1d<J, K, Method, CY, RY>;
        constexpr auto       win_x = output_cells::role_windows<CX>(rd, RX);
        constexpr auto       win_y = output_cells::role_windows<CY>(rd, RY);

        output_cells::cell_row_weights<CX> wx[fx];
        output_cells::cell_row_weights<CY> wy[fy];
#pragma unroll
        for (int i = 0; i < fx; ++i) {
            wx[i] = WX.w[i][rx];
        }
#pragma unroll
        for (int i = 0; i < fy; ++i) {
            wy[i] = WY.w[i][ry];
        }

#pragma unroll
        for (uint c = 0; c < NumChannels; ++c) {
            const float* base        = input.channel(c).ptr() + src;
            float        acc[CY][CX] = {};
#pragma unroll
            for (int ty = 0; ty < fy; ++ty) {
                float v[fx];
#pragma unroll
                for (int tx = 0; tx < fx; ++tx) {
                    v[tx] = base[ty * InW + tx];
                }
                float h[CX];
#pragma unroll
                for (int px = 0; px < CX; ++px) {
                    h[px] = 0.0f;
#pragma unroll
                    for (int tx = 0; tx < fx; ++tx) {
                        if (tx < win_x.begin[px] || tx >= win_x.end[px]) {
                            continue;
                        }
                        h[px] = fmaf(wx[tx].w[px], v[tx], h[px]);
                    }
                }
#pragma unroll
                for (int py = 0; py < CY; ++py) {
                    if (ty < win_y.begin[py] || ty >= win_y.end[py]) {
                        continue;
                    }
#pragma unroll
                    for (int px = 0; px < CX; ++px) {
                        acc[py][px] = fmaf(wy[ty].w[py], h[px], acc[py][px]);
                    }
                }
            }
#pragma unroll
            for (int py = 0; py < CY; ++py) {
#pragma unroll
                for (int px = 0; px < CX; ++px) {
                    store_fn(c, px, py, acc[py][px]);
                }
            }
        }
    }

    // Pass 1 of the two-pass resize: the vertical 1D pass of every input column that an OutW x OutH output reads,
    // into temp rows 0..OutH-1 at the input storage's column positions. cluster_lead: as for
    // output_cells::resize_output_cells. Ends with a block-wide barrier.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY, int OutW, int OutH,
             typename InputTileStorageType, typename TempTileStorageType>
    __device__ __forceinline__ void vertical_pass(const InputTileStorageType& input, TempTileStorageType& temp,
                                                  const int2 cluster_lead = int2::zero()) {
        constexpr ResizeData rd     = {J, K, Method};
        constexpr int        t      = taps(rd);
        constexpr int        in_w   = InputTileStorageType::ChannelSliceType::width;
        constexpr int        temp_w = TempTileStorageType::ChannelSliceType::width;
        constexpr int        GY     = unit(rd, OutH);
        constexpr int        fy     = footprint(rd, GY);
        constexpr int        sy     = step(rd, GY);
        constexpr int        x0     = OffX + window_start(rd, 0);
        constexpr int        y0     = OffY + window_start(rd, 0);
        // Input columns pass 2 reads.
        constexpr int                       cols = window_start(rd, OutW - 1) + t - window_start(rd, 0);
        constexpr weights<J, K, Method, GY> WY   = make_weights<J, K, Method, GY>();

        // A work item is one unit of one channel, so small tiles still fill the block.
        // One input column, GY outputs. Consecutive lanes take consecutive columns.
        constexpr uint units_v = static_cast<uint>(cols * (OutH / GY));
        for (uint u = thread_utils::get_local_id(); u < units_v * NumChannels; u += thread_utils::get_thread_count()) {
            const uint   c       = u / units_v;
            const uint   r       = u - c * units_v;
            const int    x       = x0 + cluster_lead.x + static_cast<int>(r % cols);
            const int    gy      = static_cast<int>(r / cols);
            const float* col     = channel_ptr<NumChannels>(input, c) + (y0 + cluster_lead.y + gy * sy) * in_w + x;
            float        acc[GY] = {};
#pragma unroll
            for (int i = 0; i < fy; ++i) {
                const float v = col[i * in_w];
#pragma unroll
                for (int p = 0; p < GY; ++p) {
                    const int w0 = window_offset(rd, p);
                    if (i >= w0 && i < w0 + t) {
                        acc[p] = fmaf(WY.w[p][i - w0], v, acc[p]);
                    }
                }
            }
            float* dst = channel_ptr<NumChannels>(temp, c) + gy * GY * temp_w + x;
#pragma unroll
            for (int p = 0; p < GY; ++p) {
                dst[p * temp_w] = acc[p];
            }
        }
        __syncthreads();
    }

    // OffX, OffY: position of the tile's first source pixel in the input storage (the memory halo's left, top).
    // Ends with a block-wide barrier.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY,
             typename InputTileStorageType, typename TempTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void resize_two_pass(const InputTileStorageType& input, TempTileStorageType& temp,
                                                    OutputTileStorageType& output) {
        constexpr ResizeData rd     = {J, K, Method};
        constexpr int        t      = taps(rd);
        constexpr int        out_w  = OutputTileStorageType::ChannelSliceType::width;
        constexpr int        out_h  = OutputTileStorageType::ChannelSliceType::height;
        constexpr int        temp_w = TempTileStorageType::ChannelSliceType::width;
        static_assert(fits(rd,
                           {InputTileStorageType::ChannelSliceType::width,
                            InputTileStorageType::ChannelSliceType::height},
                           {out_w, out_h}, {OffX, OffY}, {temp_w, TempTileStorageType::ChannelSliceType::height}),
                      "two-pass resize: product kernel, output tile whole units, and storage covering the halo");

        constexpr int                       GX = unit(rd, out_w);
        constexpr int                       fx = footprint(rd, GX);
        constexpr int                       sx = step(rd, GX);
        constexpr int                       x0 = OffX + window_start(rd, 0);
        constexpr weights<J, K, Method, GX> WX = make_weights<J, K, Method, GX>();

        vertical_pass<J, K, Method, NumChannels, OffX, OffY, out_w, out_h>(input, temp);

        // Pass 2: one output row, GX outputs. Consecutive lanes take consecutive rows; the temp's pitch is odd.
        constexpr uint units_h = static_cast<uint>(out_h * (out_w / GX));
        for (uint u = thread_utils::get_local_id(); u < units_h * NumChannels; u += thread_utils::get_thread_count()) {
            const uint   c   = u / units_h;
            const uint   r   = u - c * units_h;
            const int    oy  = static_cast<int>(r % out_h);
            const int    gx  = static_cast<int>(r / out_h);
            const float* row = channel_ptr<NumChannels>(temp, c) + oy * temp_w + x0 + gx * sx;
            float*       dst = channel_ptr<NumChannels>(output, c) + oy * out_w + gx * GX;
            float        v[fx];
#pragma unroll
            for (int i = 0; i < fx; ++i) {
                v[i] = row[i];
            }
#pragma unroll
            for (int p = 0; p < GX; ++p) {
                const int w0  = window_offset(rd, p);
                float     acc = 0.0f;
#pragma unroll
                for (int i = 0; i < t; ++i) {
                    acc = fmaf(WX.w[p][i], v[w0 + i], acc);
                }
                dst[p] = acc;
            }
        }
        __syncthreads();
    }

    // Register gather, no temp. A work item is a BX x BY output cell of one channel. Per footprint row it forms BX
    // horizontal 1D sums and folds them into the accumulators with the vertical 1D weights.

    // Output columns per output cell, a multiple of K.
    NPPDX_DECL_CIHD int gather_cols(uint K) {
        return K == 4 ? 4 : (K == 3 ? 6 : (K == 2 ? 4 : 2));
    }

    NPPDX_DECL_CIHD bool gather_applicable(ResizeData r) {
        const uint J = r.input_samples;
        const uint K = r.output_samples;
        return taps(r) > 1 && gather_cols(K) % static_cast<int>(K) == 0 &&
               ((J == 2 && K == 1 && r.method != interpolation_method::lanczos3) ||
                (r.method == interpolation_method::bicubic && J <= 4 && K <= 4));
    }

    // Output rows per output cell, a multiple of K; 0 if none divides the output tile. Taller output cells only while
    // the tile still has 96 work items.
    NPPDX_DECL_CIHD int gather_rows(ResizeData r, int2 out, uint num_channels) {
        const uint J  = r.input_samples;
        const uint K  = r.output_samples;
        const int  bx = gather_cols(K);
        if (out.x % bx != 0) {
            return 0;
        }
        const int items_per_row = (out.x / bx) * static_cast<int>(num_channels);
        if (K == 3) {
            return out.y % 6 == 0 ? 6 : 0;
        }
        if (K == 2 || K == 4) {
            return out.y % 8 == 0 ? 8 : (out.y % 4 == 0 ? 4 : 0);
        }
        if (J >= 3) {
            return out.y % 4 == 0 && items_per_row * (out.y / 4) >= 96 ? 4 : (out.y % 2 == 0 ? 2 : 0);
        }
        if (taps(r) >= 12 && out.y % 8 == 0 && items_per_row * (out.y / 8) >= 96) {
            return 8;
        }
        return out.y % 4 == 0 ? 4 : (out.y % 2 == 0 ? 2 : 0);
    }

    NPPDX_DECL_CIHD bool gather_fits(ResizeData r, int2 in, int2 out, int2 offset, uint num_channels,
                                     int2 max_lead = int2::zero()) {
        return gather_applicable(r) && gather_rows(r, out, num_channels) > 0 &&
               covers_windows(r, in, offset, out, max_lead);
    }

    // Floats per shared load: 4 or 2 when the rows and the slice are aligned to it and the widened reads of the
    // rightmost output cell stay inside its row, else 1.
    NPPDX_DECL_CIHD int gather_vec(ResizeData r, int in_w, int alignment, int out_w, int off_x) {
        const int bx    = gather_cols(r.output_samples);
        const int start = off_x + window_start(r, 0);
        const int last  = (out_w / bx - 1) * step(r, bx);
        const int fx    = footprint(r, bx);
        for (int vec = 4; vec > 1; vec /= 2) {
            const int sh = start % vec;
            if (in_w % vec == 0 && alignment % (4 * vec) == 0 && step(r, bx) % vec == 0 &&
                start - sh + last + (sh + fx + vec - 1) / vec * vec <= in_w) {
                return vec;
            }
        }
        return 1;
    }

    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY, int Vec,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void gather_units(const InputTileStorageType& input, OutputTileStorageType& output,
                                                 int2 cluster_lead) {
        constexpr ResizeData rd    = {J, K, Method};
        constexpr int        t     = taps(rd);
        constexpr int        in_w  = InputTileStorageType::ChannelSliceType::width;
        constexpr int        out_w = OutputTileStorageType::ChannelSliceType::width;
        constexpr int        out_h = OutputTileStorageType::ChannelSliceType::height;
        constexpr int        BX    = gather_cols(K);
        constexpr int        BY    = gather_rows(rd, {out_w, out_h}, NumChannels);
        constexpr int        fx    = footprint(rd, BX);
        constexpr int        fy    = footprint(rd, BY);
        constexpr int        sx    = step(rd, BX);
        constexpr int        sy    = step(rd, BY);
        // Loads start at the aligned column at or before the footprint; sh is the footprint's position in a row.
        constexpr int                       sh    = (OffX + window_start(rd, 0)) % Vec;
        constexpr int                       fxv   = (sh + fx + Vec - 1) / Vec * Vec;
        constexpr int                       x0    = OffX + window_start(rd, 0) - sh;
        constexpr int                       y0    = OffY + window_start(rd, 0);
        constexpr int                       cols  = out_w / BX;
        constexpr uint                      units = static_cast<uint>(cols * (out_h / BY));
        constexpr weights<J, K, Method, BX> WX    = make_weights<J, K, Method, BX>();
        constexpr weights<J, K, Method, BY> WY    = make_weights<J, K, Method, BY>();

        for (uint u = thread_utils::get_local_id(); u < units * NumChannels; u += thread_utils::get_thread_count()) {
            const uint   c   = u / units;
            const uint   r   = u - c * units;
            const int    bx  = static_cast<int>(r % cols);
            const int    by  = static_cast<int>(r / cols);
            const float* src = channel_ptr<NumChannels>(input, c) + (y0 + cluster_lead.y + by * sy) * in_w + x0 +
                               cluster_lead.x + bx * sx;
            float acc[BY][BX] = {};
#pragma unroll
            for (int ty = 0; ty < fy; ++ty) {
                float v[fxv];
                load_row<Vec>(src + ty * in_w, v);
                float hsum[BX];
#pragma unroll
                for (int px = 0; px < BX; ++px) {
                    const int w0 = window_offset(rd, px);
                    float     s  = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) {
                        s = fmaf(WX.w[px][i], v[sh + w0 + i], s);
                    }
                    hsum[px] = s;
                }
#pragma unroll
                for (int py = 0; py < BY; ++py) {
                    const int w0 = window_offset(rd, py);
                    if (ty >= w0 && ty < w0 + t) {
#pragma unroll
                        for (int px = 0; px < BX; ++px) {
                            acc[py][px] = fmaf(WY.w[py][ty - w0], hsum[px], acc[py][px]);
                        }
                    }
                }
            }
            float* dst = channel_ptr<NumChannels>(output, c) + by * BY * out_w + bx * BX;
#pragma unroll
            for (int py = 0; py < BY; ++py) {
#pragma unroll
                for (int px = 0; px < BX; ++px) {
                    dst[py * out_w + px] = acc[py][px];
                }
            }
        }
    }

    // OffX, OffY: position of the tile's first source pixel in the input storage (the memory halo's left, top).
    // cluster_lead: as for output_cells::resize_output_cells. Ends with a block-wide barrier.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void resize_gather(const InputTileStorageType& input, OutputTileStorageType& output,
                                                  const int2 cluster_lead = int2::zero()) {
        using InSlice      = typename InputTileStorageType::ChannelSliceType;
        constexpr int2 out = {OutputTileStorageType::ChannelSliceType::width,
                              OutputTileStorageType::ChannelSliceType::height};
        static_assert(gather_fits({J, K, Method}, {InSlice::width, InSlice::height}, out, {OffX, OffY}, NumChannels),
                      "separable gather: applicable ratio and method, output tile whole output cells, storage covering "
                      "the halo");
        constexpr int Vec = gather_vec({J, K, Method}, InSlice::width, int(InSlice::alignment), out.x, OffX);
        if (cluster_lead.x % Vec == 0) {
            gather_units<J, K, Method, NumChannels, OffX, OffY, Vec>(input, output, cluster_lead);
        } else {
            gather_units<J, K, Method, NumChannels, OffX, OffY, 1>(input, output, cluster_lead);
        }
        __syncthreads();
    }

} // namespace nppdx::detail::backend::resize::separable

namespace nppdx::detail::backend::resize::scatter {

    template<uint J, interpolation_method Method, uint NumChannels, int OffX, int OffY, int V,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void product_units(const InputTileStorageType& input, OutputTileStorageType& output,
                                                  int2 cluster_lead) {
        constexpr band_geometry                            G     = geometry(J, Method);
        constexpr int                                      in_w  = InputTileStorageType::ChannelSliceType::width;
        constexpr int                                      out_w = OutputTileStorageType::ChannelSliceType::width;
        constexpr int                                      out_h = OutputTileStorageType::ChannelSliceType::height;
        constexpr int                                      x0    = OffX + G.ws0;
        constexpr int                                      mis   = x0 % V;
        constexpr int                                      n     = (mis + G.lambda + V - 1) / V * V;
        constexpr int                                      units = out_w * (out_h + G.NB - 1);
        constexpr separable::weights<J, 1, Method, 1> W     = separable::make_weights<J, 1, Method, 1>();
        const int                                          tid   = int(thread_utils::get_local_id());
        const int                                          threads = int(thread_utils::get_thread_count());

        for (int base = 0; base < units; base += threads) {
            const int  u    = base + tid;
            const bool live = u < units;
            const int  ox   = live ? u % out_w : 0;
            const int  b    = live ? u / out_w : 0;
            const int  src  = (OffY + cluster_lead.y + G.ws0 + G.j * b) * in_w + (x0 + cluster_lead.x - mis + G.j * ox);
            float      acc[NumChannels][G.NB];
#pragma unroll
            for (uint c = 0; c < NumChannels; ++c) {
#pragma unroll
                for (int k = 0; k < G.NB; ++k) {
                    acc[c][k] = 0.0f;
                }
                if (live) {
                    const float* p = input.channel(c).ptr() + src;
#pragma unroll
                    for (int i = 0; i < G.j; ++i) {
                        float v[n];
                        load_row<V>(p + i * in_w, v);
                        float h = 0.0f;
#pragma unroll
                        for (int t = 0; t < G.lambda; ++t) {
                            if (W.w[0][t] != 0.0f) {
                                h = fmaf(W.w[0][t], v[mis + t], h);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < G.NB; ++k) {
                            acc[c][k] = fmaf(W.w[0][G.j * k + i], h, acc[c][k]);
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < G.NB; ++k) {
                const int oy = b - k;
                if (live && oy >= 0 && oy < out_h) {
#pragma unroll
                    for (uint c = 0; c < NumChannels; ++c) {
                        output.channel(c)(oy, ox) += acc[c][k];
                    }
                }
                __syncthreads();
            }
        }
    }

    // OffX, OffY: position of the tile's first source pixel in the input storage (the memory halo's left, top).
    // cluster_lead: as for output_cells::resize_output_cells. Ends with a block-wide barrier.
    template<uint J, uint K, interpolation_method Method, uint NumChannels, int OffX, int OffY,
             typename InputTileStorageType, typename OutputTileStorageType>
    __device__ __forceinline__ void resize_scatter_product(const InputTileStorageType& input,
                                                           OutputTileStorageType&      output,
                                                           const int2                  cluster_lead = int2::zero()) {
        constexpr int2 in  = {InputTileStorageType::ChannelSliceType::width,
                              InputTileStorageType::ChannelSliceType::height};
        constexpr int2 out = {OutputTileStorageType::ChannelSliceType::width,
                              OutputTileStorageType::ChannelSliceType::height};
        static_assert(product_applicable({J, K, Method}) && fits({J, K, Method}, in, out, int2 {OffX, OffY}),
                      "product scatter resize: J:1 multi-tap product kernels only, and the input storage must cover "
                      "the filter's halo");

        zero_fill<NumChannels>(output);
        constexpr int V = band_vec(J, Method, in.x, out.x, OffX);
        if (V == 1 || band_vec_aligned<V, NumChannels>(input, cluster_lead)) {
            product_units<J, Method, NumChannels, OffX, OffY, V>(input, output, cluster_lead);
        } else {
            product_units<J, Method, NumChannels, OffX, OffY, 1>(input, output, cluster_lead);
        }
    }

} // namespace nppdx::detail::backend::resize::scatter

namespace nppdx::detail::backend::resize {

    enum class resize_path
    {
        generic,
        output_cells,
        scatter,
        product_scatter,
        separable_gather,
    };

    // The specialized resize, in order of preference, for an output tile of `out` pixels from input storage of `in`
    // pixels with the tile's first source pixel at `offset` and cell cluster leads up to max_lead; generic when none
    // fits. Each runs at any thread count.
    NPPDX_DECL_CIHD resize_path choose_resize_path(ResizeData r, int2 in, int2 out, int2 offset, uint num_channels,
                                                   bool with_product_scatter, int2 max_lead = int2::zero()) {
        const bool scatter_fits = scatter::fits(r, in, out, offset, max_lead);
        if (with_product_scatter && scatter_fits && scatter::product_beats_gather(r)) {
            return resize_path::product_scatter;
        }
        if (separable::gather_fits(r, in, out, offset, num_channels, max_lead)) {
            return resize_path::separable_gather;
        }
        const bool cells_fit = output_cells::fits(r, in, out, offset, max_lead);
        if (scatter_fits && (!cells_fit || scatter::beats_output_cells(r))) {
            return resize_path::scatter;
        }
        return cells_fit ? resize_path::output_cells : resize_path::generic;
    }

} // namespace nppdx::detail::backend::resize

#endif // NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_SPECIALIZATIONS_HPP
