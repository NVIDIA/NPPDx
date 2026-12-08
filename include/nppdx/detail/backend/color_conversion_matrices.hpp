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

#ifndef NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_MATRICES_HPP
#define NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_MATRICES_HPP

#include "nppdx/detail/decl.hpp"
#include "nppdx/utils/matrix.hpp"
#include "nppdx/operators/color_space.hpp"
#include "nppdx/utils.hpp"

namespace nppdx::detail::backend::color_conversion {

template<typename T = double>
NPPDX_DECL_NCFHD matrix<T, 3, 3> rgb_to_ycbcr_matrix(T kr, T kb) {
    const T kg = T(1) - kr - kb;
    const T qr = T(2) * (T(1) - kr);
    const T qb = T(2) * (T(1) - kb);
    return matrix<T, 3, 3>{{
        vec{Array{{kr, kg, kb}}},
        vec{Array{{-kr / qb, -kg / qb, T(0.5)}}},
        vec{Array{{T(0.5), -kg / qr, -kb / qr}}},
    }};
}

template<typename T = double>
NPPDX_DECL_NCFHD matrix<T, 3, 3> ycbcr_to_rgb_matrix(T kr, T kb) {
    const T kg = T(1) - kr - kb;
    const T qr = T(2) * (T(1) - kr);
    const T qb = T(2) * (T(1) - kb);
    return matrix<T, 3, 3>{{
        vec{Array{{T(1), T(0), qr}}},
        vec{Array{{T(1), -qb * kb / kg, -qr * kr / kg}}},
        vec{Array{{T(1), qb, T(0)}}},
    }};
}

// BT.601 matrices. Cf. https://www.itu.int/rec/R-REC-BT.601

NPPDX_DECL_CI double bt601_kr = 0.299;
NPPDX_DECL_CI double bt601_kb = 0.114;

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> rgb_to_yuv_bt601_matrix = rgb_to_ycbcr_matrix(T(bt601_kr), T(bt601_kb));

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> yuv_bt601_to_rgb_matrix = ycbcr_to_rgb_matrix(T(bt601_kr), T(bt601_kb));

// BT.709 matrices. Cf. https://www.itu.int/rec/R-REC-BT.709

NPPDX_DECL_CI double bt709_kr = 0.2126;
NPPDX_DECL_CI double bt709_kb = 0.0722;

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> rgb_to_yuv_bt709_matrix = rgb_to_ycbcr_matrix(T(bt709_kr), T(bt709_kb));

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> yuv_bt709_to_rgb_matrix = ycbcr_to_rgb_matrix(T(bt709_kr), T(bt709_kb));

// BT.2020 matrices. Cf. https://www.itu.int/rec/R-REC-BT.2020

NPPDX_DECL_CI double bt2020_kr = 0.2627;
NPPDX_DECL_CI double bt2020_kb = 0.0593;

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> rgb_to_yuv_bt2020_matrix = rgb_to_ycbcr_matrix(T(bt2020_kr), T(bt2020_kb));

template<typename T = double>
NPPDX_DECL_CI matrix<T, 3, 3> yuv_bt2020_to_rgb_matrix = ycbcr_to_rgb_matrix(T(bt2020_kr), T(bt2020_kb));

// Select specific matrices by color space.

template<typename T = double>
NPPDX_DECL_NCFHD matrix<T, 3, 3> select_rgb_to_yuv_matrix(color_space cs) {
    switch (cs) {
        case color_space::yuv_bt601:
            return rgb_to_yuv_bt601_matrix<T>;
        case color_space::yuv_bt709:
            return rgb_to_yuv_bt709_matrix<T>;
        case color_space::yuv_bt2020:
            return rgb_to_yuv_bt2020_matrix<T>;
        default:
            fatal_error("Unsupported color space");
            return rgb_to_yuv_bt601_matrix<T>;
    }
}
template<typename T = double>
NPPDX_DECL_NCFHD matrix<T, 3, 3> select_yuv_to_rgb_matrix(color_space cs) {
    switch (cs) {
        case color_space::yuv_bt601:
            return yuv_bt601_to_rgb_matrix<T>;
        case color_space::yuv_bt709:
            return yuv_bt709_to_rgb_matrix<T>;
        case color_space::yuv_bt2020:
            return yuv_bt2020_to_rgb_matrix<T>;
        default:
            fatal_error("Unsupported color space");
            return yuv_bt601_to_rgb_matrix<T>;
    }
}

} // namespace nppdx::detail::backend::color_conversion

#endif // NPPDX_DETAIL_BACKEND_COLOR_CONVERSION_MATRICES_HPP
