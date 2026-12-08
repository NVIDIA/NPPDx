/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NPPDX_DETAIL_PIPELINE_STORAGE_UTILS_HPP
#define NPPDX_DETAIL_PIPELINE_STORAGE_UTILS_HPP

#include "nppdx/detail/config.hpp"
#include NPPDX_STD_INCLUDE_TUPLE
#include NPPDX_STD_INCLUDE_TYPE_TRAITS
#include NPPDX_STD_INCLUDE_UTILITY
#include "nppdx/detail/decl.hpp"
#include "nppdx/detail/apply.hpp"
#include "nppdx/tile_storage.hpp"
#include "nppdx/types.hpp"

namespace nppdx {
    namespace detail {

        template<class Tuple>
        NPPDX_DECL_FD auto slice_storage_tuple(unsigned char* smem) -> Tuple {
            return do_apply_until<static_cast<int>(NPPDX_STD::tuple_size_v<Tuple>)>([smem](auto... indices) {
                return shared_memory::slice_into_tile_storage<
                    NPPDX_STD::tuple_element_t<index_from_tag<NPPDX_STD::decay_t<decltype(indices)>>::value, Tuple>...>(
                    smem);
            });
        }

        template<class...>
        struct dependent_false: NPPDX_STD::false_type {
        };

        template<int Slot, class StorageTuple>
        NPPDX_DECL_FD decltype(auto) get_pipeline_storage_slot(StorageTuple& storages) {
            static_assert(Slot >= 0, "Pipeline storage slot must be bound before it can be accessed");
            return NPPDX_STD::get<static_cast<size_t>(Slot)>(storages);
        }

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_STORAGE_UTILS_HPP
