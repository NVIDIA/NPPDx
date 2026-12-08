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

#ifndef NPPDX_UTILS_VEC_HPP
#define NPPDX_UTILS_VEC_HPP

#include "nppdx/detail/apply.hpp"
#include "nppdx/detail/config.hpp"
#include "nppdx/detail/ctad_decl.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/utils.hpp"
#include "nppdx/types.hpp"

#include <commondx/type_list.hpp>

#include NPPDX_STD_INCLUDE_TYPE_TRAITS

namespace nppdx {


    template<typename T, int N>
    struct vec;

    template<typename T, int N>
    NPPDX_CTAD_DECL_HD vec(const Array<T, N>&) -> vec<T, N>;

    template<class CallableTP, class... T, int... N>
    NPPDX_DECL_CFHD auto vec_apply(CallableTP&& fn, const vec<T, N>&... vecs) {
        return vec{array_apply(fn, vecs.values...)};
    }

    template<typename T, int N>
    struct vec {
        using value_type = T;
        NPPDX_DECL_SC int Size = N;

        Array<T, N> values;

        // Constructors and static creation functions.

        vec() = default;

        NPPDX_DECL_CFHD vec(Array<T, N> values_): values(NPPDX_STD::move(values_)) {}

        template<typename U>
        explicit NPPDX_DECL_CFHD vec(const vec<U, N>& other): vec(other.values.template cast<T>()) {}

        NPPDX_DECL_NSCFHD vec uniform(T val) { return {Array<T, N>::uniform(val)}; }

        NPPDX_DECL_NSCFHD vec zero() { return uniform(0); }

        // Non-static member functions.

        NPPDX_DECL_NCHD       T& operator[](int i)       { return values[i]; }
        NPPDX_DECL_NCHD const T& operator[](int i) const { return values[i]; }

        template<typename U>
        [[nodiscard]] friend NPPDX_DECL_CFHD vec<U, N> vec_cast(const vec& v) {
            return vec<U, N>(v);
        }

        NPPDX_DECL_NCHD T dot(const vec& other) const {
            T result = -T(0); // Compiler is allowed to optimize out x + (-0.0) but not x + 0.0.
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int i = 0; i < N; i++) {
                result += values[i] * other.values[i];
            }
            return result;
        }


        NPPDX_DECL_NCHD vec ceil_div(const vec& other) const { return vec_apply(nppdx::ceil_div<T>, *this, other); }

        template<int Dir>
        NPPDX_DECL_NCHD vec dir_quot(const vec& other) const { return vec_apply(nppdx::dir_quot<Dir, T>, *this, other); }

        template<int Dir>
        NPPDX_DECL_NCHD vec dir_rem(const vec& other) const { return vec_apply(nppdx::dir_rem<Dir, T>, *this, other); }

        NPPDX_DECL_NCHD bool is_zero() const { return for_all(values, [](const T& x) { return x == 0; }); }

        // Unary operators.

        NPPDX_DECL_NCHD vec operator-() const { return vec_apply([](const T& x) { return T(-x); }, *this); }

        // Hidden-friend operator definitions.

        #define NPPDX_PRIVATE_DEFINE_VEC_BINARY_OPERATOR(Op, RetT) \
            [[nodiscard]] friend NPPDX_DECL_CHD vec<RetT, N> operator Op(const vec& a, const vec& b) { \
                return vec_apply([](const T& x, const T& y) { return RetT(x Op y); }, a, b); \
            } \
            [[nodiscard]] friend NPPDX_DECL_CHD vec<RetT, N> operator Op(const vec& a, const T& b) { \
                return vec_apply([&b](const T& x) { return RetT(x Op b); }, a); \
            } \
            [[nodiscard]] friend NPPDX_DECL_CHD vec<RetT, N> operator Op(const T& a, const vec& b) { \
                return vec_apply([&a](const T& y) { return RetT(a Op y); }, b); \
            }

        #define NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(Op) NPPDX_PRIVATE_DEFINE_VEC_BINARY_OPERATOR(Op, T)
        #define NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(Op) NPPDX_PRIVATE_DEFINE_VEC_BINARY_OPERATOR(Op, bool)

        NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(+)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(-)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(*)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(/)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR(%)

        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(==)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(!=)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(<)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(<=)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(>)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(>=)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(&&)
        NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR(||)

        #undef NPPDX_PRIVATE_DEFINE_VEC_BINARY_OPERATOR
        #undef NPPDX_PRIVATE_DEFINE_VEC_BINARY_ARITHMETIC_OPERATOR
        #undef NPPDX_PRIVATE_DEFINE_VEC_BINARY_LOGICAL_OPERATOR
    };

    // Boolean reductions.

    template<int N>
    NPPDX_DECL_NCFHD bool all(const vec<bool, N>& a) {
        return detail::do_apply_until<N>([&](auto... idxs) {
            return (a[idxs.value] && ...);
        });
    }

    template<int N>
    NPPDX_DECL_NCFHD bool any(const vec<bool, N>& a) {
        return detail::do_apply_until<N>([&](auto... idxs) {
            return (a[idxs.value] || ...);
        });
    }

    template<typename U, typename T>
    NPPDX_DECL_CFHD NPPDX_STD::enable_if_t<NPPDX_STD::is_scalar_v<T>, U> vec_cast(const T& scalar) {
        return U(scalar);
    }

} // namespace nppdx

#endif // NPPDX_UTILS_VEC_HPP
