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

#ifndef NPPDX_UTILS_MATRIX_HPP
#define NPPDX_UTILS_MATRIX_HPP

#include "nppdx/detail/apply.hpp"
#include "nppdx/detail/config.hpp"
#include "nppdx/detail/ctad_decl.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/utils/vec.hpp"

namespace nppdx {

// A limited matrix implementation supporting multiplication with other matrices, and with vectors as the RHS. Features
// specializations for diagonal matrices, scalar matrices (represented as scalars), and identity matrices to reduce the
// number of operations during matrix multiplications.

template<typename T, int N, int M>
struct matrix;

template<typename T, int N, int M>
NPPDX_CTAD_DECL_HD matrix(Array<vec<T, M>, N>) -> matrix<T, N, M>;

template<typename T, int N>
struct diag_matrix;

template<typename T, int N>
NPPDX_CTAD_DECL_HD diag_matrix(vec<T, N>) -> diag_matrix<T, N>;

struct identity_matrix;

template<typename T, int N, int M>
struct matrix {
    using value_type = T;
    NPPDX_DECL_SC int RowsV = N;
    NPPDX_DECL_SC int ColsV = M;

    Array<vec<T, M>, N> values;

    matrix() = default;

    NPPDX_DECL_CFHD matrix(Array<vec<T, M>, N> values_): values(NPPDX_STD::move(values_)) {}

    NPPDX_DECL_NCFHD const vec<T, M>& row(int i) const { return values[i]; }

    NPPDX_DECL_NCFHD const vec<T, M>& operator[](int i) const { return values[i]; }

    NPPDX_DECL_NCFHD vec<T, N> col(int j) const {
        return array_apply([j](const vec<T, M>& row) {
            return row[j];
        }, values);
    }

    template<typename U>
    explicit NPPDX_DECL_CFHD matrix(const matrix<U, N, M>& other):
        matrix(array_apply([](const vec<U, M>& row) { return vec<T, M>(row); }, other.values))
    {}

    template<typename U>
    [[nodiscard]] friend NPPDX_DECL_CFHD matrix<U, N, M> mat_cast(const matrix& mat) { return matrix<U, N, M>(mat); }

    [[nodiscard]] friend NPPDX_DECL_CFHD vec<T, N> operator*(const matrix& lhs, const vec<T, M>& rhs) {
        return vec{array_apply([&rhs](const vec<T, M>& lhs_row) {
            return lhs_row.dot(rhs);
        }, lhs.values)};
    }

    template<int K>
    [[nodiscard]] friend NPPDX_DECL_CFHD matrix<T, N, K> operator*(const matrix& lhs, const matrix<T, M, K>& rhs) {
        return matrix<T, N, K>(array_apply([&rhs](const vec<T, M>& lhs_row) {
            return detail::do_apply_until<K>([&lhs_row, &rhs](auto... idxs) {
                return vec{Array{{lhs_row.dot(rhs.col(idxs.value))...}}};
            });
        }, lhs.values));
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD matrix operator*(const matrix& lhs, const diag_matrix<T, M>& rhs) {
        return matrix(array_apply([&rhs](const vec<T, M>& lhs_row) {
            return lhs_row * rhs.values;
        }, lhs.values));
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD matrix operator*(const diag_matrix<T, N>& lhs, const matrix& rhs) {
        return matrix(array_apply([](const T& lhs_entry, const vec<T, M>& rhs_row) {
            return lhs_entry * rhs_row;
        }, lhs.values.values, rhs.values));
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD matrix operator*(const matrix& lhs, const T& rhs) {
        return matrix(array_apply([&rhs](const vec<T, M>& lhs_row) {
            return lhs_row * rhs;
        }, lhs.values));
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD matrix operator*(const T& lhs, const matrix& rhs) {
        return matrix(array_apply([&lhs](const vec<T, M>& rhs_row) {
            return lhs * rhs_row;
        }, rhs.values));
    }
};

template<typename T, int N>
struct diag_matrix {
    using value_type = T;
    NPPDX_DECL_SC int RowsV = N;
    NPPDX_DECL_SC int ColsV = N;

    vec<T, N> values;

    diag_matrix() = default;

    NPPDX_DECL_CFHD diag_matrix(vec<T, N> values_): values(NPPDX_STD::move(values_)) {}

    template<typename U>
    [[nodiscard]] friend NPPDX_DECL_CFHD diag_matrix<U, N> mat_cast(const diag_matrix& mat) {
        return diag_matrix<U, N>(vec<U, N>(mat.values));
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD vec<T, N> operator*(const diag_matrix& lhs, const vec<T, N>& rhs) {
        return lhs.values * rhs;
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD diag_matrix operator*(const diag_matrix& lhs, const diag_matrix& rhs) {
        return diag_matrix(lhs.values * rhs.values);
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD diag_matrix operator*(const diag_matrix& lhs, const T& rhs) {
        return diag_matrix(lhs.values * rhs);
    }

    [[nodiscard]] friend NPPDX_DECL_CFHD diag_matrix operator*(const T& lhs, const diag_matrix& rhs) {
        return diag_matrix(lhs * rhs.values);
    }
};

template<typename U, typename T>
NPPDX_DECL_CFHD NPPDX_STD::enable_if_t<NPPDX_STD::is_scalar_v<T>, U> mat_cast(const T& scalar) {
    return U(scalar);
}

struct identity_matrix {
    template<typename U>
    [[nodiscard]] friend NPPDX_DECL_CFHD const identity_matrix& mat_cast(const identity_matrix& mat) { return mat; }

    template<typename T>
    [[nodiscard]] friend NPPDX_DECL_CFHD T operator*(const T& lhs, const identity_matrix&) { return lhs; }

    template<typename T>
    [[nodiscard]] friend NPPDX_DECL_CFHD T operator*(const identity_matrix&, const T& rhs) { return rhs; }

    // Tie-breaker
    [[nodiscard]] friend NPPDX_DECL_CFHD identity_matrix operator*(const identity_matrix&, const identity_matrix&) { return {}; }
};

} // namespace nppdx

#endif // NPPDX_UTILS_MATRIX_HPP
