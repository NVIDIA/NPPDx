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

#ifndef NPPDX_DETAIL_PIPELINE_DESCRIPTION_UTILS_HPP
#define NPPDX_DETAIL_PIPELINE_DESCRIPTION_UTILS_HPP

#include "commondx/type_list.hpp"
#include "commondx/traits/dx_traits.hpp"

#include "nppdx/detail/config.hpp"
#include NPPDX_STD_INCLUDE_TYPE_TRAITS
#include NPPDX_STD_INCLUDE_UTILITY
#include "nppdx/detail/decl.hpp"
#include "nppdx/detail/nppdx_description_arithmetic.hpp"
#include "nppdx/operators/execution.hpp"
#include "nppdx/operators/sm.hpp"
#include "nppdx/operators/tile_layout.hpp"
#include "nppdx/traits/nppdx_traits.hpp"

namespace nppdx {
    namespace detail {
        template<class PipelineArgsT, class... PartialOps>
        struct pipeline_core_composer;

        // Convert full/partial executions back to semantic descriptions.
        template<class Desc>
        struct convert_to_description {
            using type = Desc;
        };

        template<class... Ops>
        struct convert_to_description<nppdx::detail::nppdx_description<Ops...>> {
            using type = nppdx::detail::nppdx_description<Ops...>;
        };

        template<class... Ops>
        struct convert_to_description<nppdx::detail::nppdx_execution<Ops...>> {
            using type = nppdx::detail::nppdx_description<Ops...>;
        };

        template<class... Ops>
        struct convert_to_description<nppdx::detail::nppdx_execution_partial<Ops...>> {
            using type = nppdx::detail::nppdx_description<Ops...>;
        };

        template<class Desc>
        using as_description_t =
            typename convert_to_description<NPPDX_STD::remove_cv_t<NPPDX_STD::remove_reference_t<Desc>>>::type;

        // Utilities to strip specific operators from a description.
        template<class Desc>
        using strip_sm_t =
            commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type, nppdx::operator_type::sm>;

        template<class Desc>
        using strip_block_t =
            commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type, nppdx::operator_type::block>;

        template<class Desc>
        using strip_tile_size_t =
            commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type, nppdx::operator_type::tile_size>;

        template<class Desc>
        using strip_memory_halo_t =
            commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type, nppdx::operator_type::memory_halo>;

        template<class Desc>
        using strip_cumulative_halo_t = commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type,
                                                                   nppdx::operator_type::cumulative_halo>;

        template<class Desc>
        using strip_tile_origin_t =
            commondx::detail::filter_t<as_description_t<Desc>, nppdx::operator_type, nppdx::operator_type::tile_origin>;

        template<class Desc>
        using strip_pipeline_managed_t = strip_tile_origin_t<
            strip_cumulative_halo_t<strip_memory_halo_t<strip_tile_size_t<strip_block_t<strip_sm_t<Desc>>>>>>;

        template<unsigned int SMArch, class PartialDesc>
        struct as_execution {
            using type = decltype(strip_block_t<strip_sm_t<PartialDesc>>() + nppdx::SM<SMArch>() + nppdx::Block());
        };

        template<unsigned int SMArch, class... Ops>
        struct as_execution<SMArch, nppdx::detail::nppdx_execution<Ops...>> {
            using type = nppdx::detail::nppdx_execution<Ops...>;
        };

        template<unsigned int SMArch, class PartialDesc>
        using as_execution_t = typename as_execution<SMArch, PartialDesc>::type;

        // Rebuild a description with the tile and halo values derived by pipeline analysis.
        template<class Desc, unsigned int TileX, unsigned int TileY>
        using with_tile_size_t =
            as_description_t<decltype(strip_pipeline_managed_t<Desc>() + TileSize<TileX, TileY>())>;

        template<class Desc, class RepeatedStageArgsT>
        using apply_repeated_stage_args_t =
            as_description_t<decltype(as_description_t<Desc>() + strip_tile_size_t<strip_sm_t<RepeatedStageArgsT>>())>;

        // Inject the complete execution layout when assembling an operation description.
        template<class Desc, unsigned int TileX, unsigned int TileY, unsigned int MemoryHaloL, unsigned int MemoryHaloR,
                 unsigned int MemoryHaloT, unsigned int MemoryHaloB, unsigned int CumulativeHaloL,
                 unsigned int CumulativeHaloR, unsigned int CumulativeHaloT, unsigned int CumulativeHaloB>
        using with_layout_t =
            as_description_t<decltype(with_tile_size_t<Desc, TileX, TileY>() +
                                      MemoryHalo<Int2D<MemoryHaloL, MemoryHaloT>, Int2D<MemoryHaloR, MemoryHaloB>>() +
                                      CumulativeHalo<Int2D<CumulativeHaloL, CumulativeHaloT>,
                                                     Int2D<CumulativeHaloR, CumulativeHaloB>>())>;

        template<class PipelineArgsT, class TypeList, class IndexSeq>
        struct make_core_composer_from_indices;

        template<class PipelineArgsT, class TypeList, unsigned int... Is>
        struct make_core_composer_from_indices<PipelineArgsT, TypeList,
                                               NPPDX_STD::integer_sequence<unsigned int, Is...>> {
            using type =
                pipeline_core_composer<PipelineArgsT,
                                       typename commondx::type_list_element<static_cast<int>(Is), TypeList>::type...>;
        };

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_DESCRIPTION_UTILS_HPP
