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

#ifndef NPPDX_DETAIL_PIPELINE_OP_ASSEMBLER_HPP
#define NPPDX_DETAIL_PIPELINE_OP_ASSEMBLER_HPP

#include "nppdx/detail/pipeline/analysis.hpp"
#include "nppdx/detail/pipeline/description_utils.hpp"
#include "nppdx/detail/pipeline/storage_utils.hpp"
#include "nppdx/traits/nppdx_traits.hpp"

namespace nppdx {
    namespace detail {

        // Assembles description and execution types for core operations (optional ingest followed by compute).
        // It owns the pipeline operator value and the constexpr pipeline_value_analysis result derived from it.
        // Each operation is assembled once using its execution layout, including the domain memory halo and
        // the operation cumulative halo.
        template<class PipelineArgsT, class... PartialOps>
        struct core_op_assembler {
            NPPDX_DECL_SC auto operator_value = get_pipeline_operator<PipelineArgsT, PartialOps...>();
            NPPDX_DECL_SC auto analysis       = analyze_pipeline(operator_value);

            NPPDX_DECL_SC unsigned int SM = sm_of_v<PipelineArgsT>;

            using RepeatedStageArgsT = PipelineArgsT;
            using partial_list       = commondx::type_list<PartialOps...>;

            template<unsigned int I>
            using partial_op_t = typename commondx::type_list_element<static_cast<int>(I), partial_list>::type;

            template<unsigned int I>
            using semantic_desc_t = apply_repeated_stage_args_t<partial_op_t<I>, RepeatedStageArgsT>;

            template<unsigned int I>
            using op_desc_t = with_layout_t<semantic_desc_t<I>, analysis.finalized_layout(I).nominal_size.x,
                                            analysis.finalized_layout(I).nominal_size.y,
                                            analysis.finalized_layout(I).memory_halo.left_top.x,
                                            analysis.finalized_layout(I).memory_halo.right_bottom.x,
                                            analysis.finalized_layout(I).memory_halo.left_top.y,
                                            analysis.finalized_layout(I).memory_halo.right_bottom.y,
                                            analysis.finalized_layout(I).cumulative_halo.left_top.x,
                                            analysis.finalized_layout(I).cumulative_halo.right_bottom.x,
                                            analysis.finalized_layout(I).cumulative_halo.left_top.y,
                                            analysis.finalized_layout(I).cumulative_halo.right_bottom.y>;

            template<unsigned int I>
            using op_exec_t = as_execution_t<SM, op_desc_t<I>>;

            template<unsigned int... Is>
            NPPDX_DECL_SC bool executions_are_complete(NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                return (... && is_complete_nppdx_execution_v<op_exec_t<Is>>);
            }

            static_assert(
                executions_are_complete(NPPDX_STD::make_integer_sequence<unsigned int, sizeof...(PartialOps)> {}),
                "Pipeline assembly must produce complete NPPDx executions");

            template<unsigned int I>
            using stage_temp_storage_t = first_tuple_element_or_void_t<temp_of_t<op_exec_t<I>>>;
        };

        // Assembles operator types for the full pipeline, including trailing exgest stages.
        // CoreImpl is pipeline_core_composer: it obtains layouts and logical slots from the value-only
        // pipeline_value_analysis, uses core_op_assembler to form core operator types, and selects the
        // shared-memory storage types and arena plan. This wrapper forwards those core descriptions and
        // assembles exgest descriptions using the final domain's tile and memory halo. It also exposes the
        // first and last executions used to derive launch properties. The storage plan remains in CoreImpl.
        template<class PipelineArgsT, class TypeList, class CoreImpl, unsigned int CoreOpCount, unsigned int OpCount>
        struct op_assembler {
            template<unsigned int I>
            using all_op_t = typename commondx::type_list_element<static_cast<int>(I), TypeList>::type;

            template<unsigned int I>
            using exgest_repeated_desc_t = apply_repeated_stage_args_t<all_op_t<I>, PipelineArgsT>;

            NPPDX_DECL_SC unsigned int final_domain_index   = CoreImpl::domain_count - 1;
            NPPDX_DECL_SC Halo4        final_domain_halo    = CoreImpl::template domain_halo<final_domain_index>();
            NPPDX_DECL_SC unsigned int terminal_stage_index = OpCount - 1;

            // Exgest uses the final domain's allocation and has no cumulative compute halo.
            template<unsigned int I>
            using exgest_op_desc_t = as_description_t<decltype(
                with_layout_t<exgest_repeated_desc_t<I>, CoreImpl::output_tile.x, CoreImpl::output_tile.y,
                              final_domain_halo.left_top.x, final_domain_halo.right_bottom.x,
                              final_domain_halo.left_top.y, final_domain_halo.right_bottom.y, 0, 0, 0, 0>() +
                NPPDX_MAKE_TILE_ORIGIN(CoreImpl::final_tile_origin)())>;

            template<unsigned int I, bool IsCoreOp>
            struct op_desc_selector {
                using type = typename CoreImpl::template op_desc<I>;
            };

            template<unsigned int I>
            struct op_desc_selector<I, false> {
                static_assert(I < OpCount, "pipeline_composer::description index out of range");
                using type = exgest_op_desc_t<I>;
            };

            template<unsigned int I>
            using op_desc_t = typename op_desc_selector<I, (I < CoreOpCount)>::type;

            template<unsigned int I>
            using op_exec_t = as_execution_t<sm_of_v<PipelineArgsT>, op_desc_t<I>>;

            template<unsigned int... Is>
            NPPDX_DECL_SC bool executions_are_complete(NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                return (... && is_complete_nppdx_execution_v<op_exec_t<Is>>);
            }

            static_assert(executions_are_complete(NPPDX_STD::make_integer_sequence<unsigned int, OpCount> {}),
                          "Pipeline assembly must produce complete NPPDx executions");

            using launch_input_exec_t  = op_exec_t<0>;
            using launch_output_exec_t = op_exec_t<terminal_stage_index>;
        };

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_OP_ASSEMBLER_HPP
