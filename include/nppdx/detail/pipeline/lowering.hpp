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

#ifndef NPPDX_DETAIL_PIPELINE_LOWERING_HPP
#define NPPDX_DETAIL_PIPELINE_LOWERING_HPP

#include "nppdx/detail/pipeline/description_utils.hpp"
#include "nppdx/detail/pipeline/validation.hpp"
#include "nppdx/detail/pipeline/value_types.hpp"
#include "nppdx/operators/operation_operator_traits.hpp"
#include "nppdx/traits/nppdx_traits.hpp"

namespace nppdx {
    namespace detail {

        template<class Desc>
        NPPDX_DECL_CI Tile2 apply_stage_output_nominal_tile(Tile2 input_tile) {
            using op_op_data = operation_operator_of<Desc>;
            return operation_operator_traits<typename op_op_data::tag_type>::get_output_nominal_tile(
                op_op_data::type::value, input_tile);
        }

        template<class Desc>
        NPPDX_DECL_CI storage_config apply_stage_storage_config(layout_props layout) {
            using op_op_data = operation_operator_of<Desc>;
            return operation_operator_traits<typename op_op_data::tag_type>::get_storage_config(op_op_data::type::value,
                                                                                                layout);
        }

        NPPDX_DECL_CI Halo4 apply_resize_backprop_halo(Halo4 halo, simple_optional<resize_analysis_info> resize_info) {
            if (!resize_info.has_value()) {
                return halo;
            }
            return nppdx::scale_halo(halo, resize_info.value().input_samples, resize_info.value().output_samples);
        }

        // The source a stage reads around its input tile. A compute Resize reads the filter windows of the cell
        // clusters the tile computes.
        NPPDX_DECL_CI Halo4 stage_read_halo(Halo4 local_halo, simple_optional<resize_analysis_info> resize_info,
                                            Tile2 input_tile) {
            if (!resize_info.has_value()) {
                return local_halo;
            }
            const resize_analysis_info info = resize_info.value();
            return resize_halo({info.input_samples, info.output_samples, info.method}, input_tile, resize_cell_size());
        }

        template<class Desc>
        NPPDX_DECL_CI simple_optional<resize_analysis_info> get_resize_analysis_info() {
            if constexpr (has_operator_v<operator_type::resize, Desc>) {
                using resize_op = get_t<operator_type::resize, Desc>;
                return resize_analysis_info {resize_op::input_samples, resize_op::output_samples, resize_op::method};
            } else {
                return simple_nullopt;
            }
        }

        template<class Desc>
        NPPDX_DECL_CI simple_optional<ExgestResizeData> get_exgest_resize_info() {
            if constexpr (desc_stage_kind_of<Desc>() == desc_stage_kind::exgest_resize) {
                return exgest_resize_of_v<Desc>;
            } else {
                return simple_nullopt;
            }
        }

        template<operator_type OpT, class Desc, class ValueT>
        NPPDX_DECL_CI void get_into(simple_optional<ValueT>& destination) {
            if constexpr (has_operator_v<OpT, Desc>) {
                destination = get_t<OpT, Desc>::value;
            }
        }

        template<class Desc>
        NPPDX_DECL_CI partial_layout_props make_partial_layout_props() {
            partial_layout_props layout {simple_nullopt, simple_nullopt, simple_nullopt};
            get_into<operator_type::tile_size, Desc>(layout.nominal_size);
            get_into<operator_type::memory_halo, Desc>(layout.memory_halo);
            get_into<operator_type::cumulative_halo, Desc>(layout.cumulative_halo);
            return layout;
        }

        template<class Desc>
        NPPDX_DECL_CI partial_exec_op_common make_partial_exec_op_common() {
            partial_exec_op_common common {};
            common.layout = make_partial_layout_props<Desc>();
            get_into<operator_type::input_output, Desc>(common.input_output);
            get_into<operator_type::ingest, Desc>(common.ingest_data);
            get_into<operator_type::output_format, Desc>(common.output_format);
            get_into<operator_type::sm, Desc>(common.sm);
            get_into<operator_type::function, Desc>(common.function_tag);
            get_into<operator_type::block_dim, Desc>(common.block_dim);
            common.has_block = has_operator_v<operator_type::block, Desc>;
            return common;
        }

        template<class Desc>
        NPPDX_DECL_CI PartialExecOperator make_partial_exec_operator() {
            constexpr partial_exec_op_common common            = make_partial_exec_op_common<Desc>();
            constexpr bool                   has_valid_payload = validate_stage_function_payload<Desc>();
            static_assert(
                common.has_valid_semantics(),
                "Pipeline partial ops must be semantic stage descriptions: ingest requires InputFormat, "
                "exgest requires OutputFormat, and compute stages require Function without mixed I/O operators");
            static_assert(has_valid_payload,
                          "Function<> descriptions must include exactly one matching payload operator");

            // Avoid instantiating payload-dependent traits for descriptions rejected above.
            if constexpr (common.has_valid_semantics() && has_valid_payload) {
                return {
                    common,
                    local_halo_of_v<Desc>,
                    &apply_stage_output_nominal_tile<Desc>,
                    &apply_stage_storage_config<Desc>,
                    get_resize_analysis_info<Desc>(),
                    get_exgest_resize_info<Desc>(),
                };
            } else {
                return {};
            }
        }

        template<class... Ops>
        NPPDX_DECL_CI Array<PartialExecOperator, sizeof...(Ops)> make_partial_exec_operators() {
            return {{make_partial_exec_operator<Ops>()...}};
        }

        template<int StageCount>
        struct PipelineOperator {
            partial_exec_op_common                 repeated_stage_args;
            Array<PartialExecOperator, StageCount> stages;

            NPPDX_DECL_NCFHD unsigned int pipeline_sm() const { return repeated_stage_args.sm.value(); }

            NPPDX_DECL_NCFHD Tile2 input_nominal_tile() const {
                return repeated_stage_args.layout.nominal_size.value();
            }
        };

        template<class PipelineArgsT, class... PartialOps>
        NPPDX_DECL_CI auto get_pipeline_operator() {
            using RepeatedStageArgsT = PipelineArgsT;
            static_assert(is_supported_repeated_stage_args<RepeatedStageArgsT>(),
                          "Common pipeline arguments require SM<...> and TileSize<...>, and support optional "
                          "pipeline-wide BlockDim<...>");

            return PipelineOperator<int(sizeof...(PartialOps))> {
                /*repeated_stage_args=*/make_partial_exec_op_common<RepeatedStageArgsT>(),
                /*stages=*/make_partial_exec_operators<PartialOps...>(),
            };
        }

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_LOWERING_HPP
