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

#ifndef NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_COMMON_HPP
#define NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_COMMON_HPP

// Kernels and windows shared by the generic and the specialized resizes. Output pixel `out` maps to the continuous
// source pixel index ((2 * out + 1) * J - K) / (2 * K), so the phases repeat every K output pixels (J source pixels)
// on each axis.

#include "nppdx/detail/backend/constexpr_math.hpp"
#include "nppdx/detail/backend/resize/resize_geometry.hpp"
#include "nppdx/detail/database/thread_utils.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/operators/function.hpp"
#include "nppdx/types.hpp"

namespace nppdx::detail::backend::resize {

    // The ratios whose cells take compile-time weights at any tile.
    NPPDX_DECL_CIHD bool has_compile_time_weights(uint J, uint K) {
        return (J == 1 && K >= 2 && K <= 4) || (K == 1 && J >= 2 && J <= 4) || (J == 2 && K == 3) ||
               (J == 3 && K == 2) || (J == 3 && K == 4) || (J == 4 && K == 3);
    }

    // Kernel argument scale. For antialiasing, a downscale stretches the kernel by J/K so it covers the radius that
    // filter_props::radius_num/radius_den (and so the tap count) already reserve.
    NPPDX_DECL_CIHD double kernel_scale(uint J, uint K) {
        return J > K ? double(K) / double(J) : 1.0;
    }

    NPPDX_DECL_CIHD double source_position(int out, uint J, uint K) {
        return (double((2 * out + 1) * int(J)) - K) / (2.0 * K);
    }

    // The 1D kernel at x, in kernel units.
    NPPDX_DECL_CIHD float kernel_1d(interpolation_method method, float x) {
        switch (method) {
            case interpolation_method::nearest: return constexpr_math::const_abs(x) <= 0.5f ? 1.0f : 0.0f;
            case interpolation_method::bilinear: return constexpr_math::bilinear(x);
            case interpolation_method::bicubic: return constexpr_math::bicubic(x);
            default: return constexpr_math::lanczos3(x);
        }
    }

    NPPDX_DECL_CIHD int taps(ResizeData r) {
        return int(get_filter_props(r.method).taps(r.input_samples, r.output_samples));
    }

    NPPDX_DECL_CIHD int window_start(ResizeData r, int out) {
        return resize_window_start(out, r.input_samples, r.output_samples, taps(r));
    }

    // How far the window of output o + p starts after the window of output o.
    NPPDX_DECL_CIHD int window_offset(ResizeData r, int p, int o = 0) {
        return window_start(r, o + p) - window_start(r, o);
    }

    // Source pixels read by the windows of the n outputs starting at output o.
    NPPDX_DECL_CIHD int footprint(ResizeData r, int n, int o = 0) {
        return window_offset(r, n - 1, o) + taps(r);
    }

    // Source pixels that n outputs advance, n a multiple of K.
    NPPDX_DECL_CIHD int step(ResizeData r, int n) {
        return int(r.input_samples) * n / int(r.output_samples);
    }

    // Output `out`'s 1D weights, normalized to sum to 1: w[i] is for source window_start(r, out) + i.
    NPPDX_DECL_CIHD void window_weights(ResizeData r, int out, float* w) {
        const int    t     = taps(r);
        const int    s0    = window_start(r, out);
        const double c     = source_position(out, r.input_samples, r.output_samples);
        const double scale = kernel_scale(r.input_samples, r.output_samples);
        double       sum   = 0.0;
        for (int i = 0; i < t; ++i) {
            sum += kernel_1d(r.method, float((c - (s0 + i)) * scale));
        }
        for (int i = 0; i < t; ++i) {
            w[i] = float(kernel_1d(r.method, float((c - (s0 + i)) * scale)) / sum);
        }
    }

    // The input storage, `in` pixels with the tile's first source pixel at `offset`, holds the windows of outputs
    // 0 .. out - 1 for every cell cluster lead up to max_lead.
    NPPDX_DECL_CIHD bool covers_windows(ResizeData r, int2 in, int2 offset, int2 out, int2 max_lead = int2::zero()) {
        const int2 last = {window_start(r, out.x - 1), window_start(r, out.y - 1)};
        return all(offset + int2::uniform(window_start(r, 0)) >= int2::zero()) &&
               all(offset + max_lead + last + int2::uniform(taps(r)) <= in);
    }

    // Distance from this block's tile origin forward to its first cell cluster.
    __device__ __forceinline__ int2 tile_cell_cluster_lead(uint2 input_nominal, uint2 cell, uint J, uint K) {
        return resize_cell_cluster_lead(thread_utils::get_tile_idx() * int2(input_nominal), cell, J, K);
    }

} // namespace nppdx::detail::backend::resize

#endif // NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_COMMON_HPP
