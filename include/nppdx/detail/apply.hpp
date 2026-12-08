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

#ifndef NPPDX_DETAIL_APPLY_HPP
#define NPPDX_DETAIL_APPLY_HPP

#include "nppdx/detail/config.hpp"
#include "nppdx/detail/decl.hpp"
#include NPPDX_STD_INCLUDE_UTILITY

namespace nppdx::detail {

    template<int I>
    struct index_tag {
        NPPDX_DECL_SC int value = I;
    };

    template<class T>
    struct index_from_tag;

    template<int I>
    struct index_from_tag<index_tag<I>> {
        NPPDX_DECL_SC int value = I;
    };

    template<class F, int... I>
    NPPDX_DECL_CHD auto do_apply(F&& f, NPPDX_STD::integer_sequence<int, I...>) {
        return f(index_tag<I> {}...);
    }

    template<int I, class F>
    NPPDX_DECL_CHD auto do_apply_until(F&& f) {
        return do_apply(NPPDX_STD::forward<F>(f), NPPDX_STD::make_integer_sequence<int, I> {});
    }

} // namespace nppdx::detail

#endif // NPPDX_DETAIL_APPLY_HPP
