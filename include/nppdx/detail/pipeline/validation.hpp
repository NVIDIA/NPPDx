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

#ifndef NPPDX_DETAIL_PIPELINE_VALIDATION_HPP
#define NPPDX_DETAIL_PIPELINE_VALIDATION_HPP

#include "nppdx/detail/pipeline/description_utils.hpp"
#include "nppdx/detail/pipeline/value_types.hpp"

namespace nppdx {
    namespace detail {

        template<class Desc>
        NPPDX_DECL_CI desc_stage_kind desc_stage_kind_of() {
            if constexpr (has_operator_v<operator_type::input_output, Desc>) {
                constexpr input_output_direction direction = input_output_direction_of_v<Desc>;
                return direction == input_output_direction::ingest          ? desc_stage_kind::ingest
                       : direction == input_output_direction::exgest_resize ? desc_stage_kind::exgest_resize
                                                                            : desc_stage_kind::exgest;
            } else if constexpr (has_operator_v<operator_type::function, Desc>) {
                return desc_stage_kind::compute;
            } else {
                return desc_stage_kind::invalid;
            }
        }

        // A compute stage partial must carry both Function<> and its matching payload
        // operator (BoxBlur, GammaTransform, ColorConvert, Resize, ...). Without the
        // payload, operation_operator_of would silently fall back to a default operator
        // value, which is almost certainly not what the user wants. This check used to
        // live as a static_assert inside operation_operator_of itself; it now lives at
        // typed pipeline lowering so the trait stays a pure type-mapping utility.
        template<class Desc>
        NPPDX_DECL_CI bool validate_stage_function_payload() {
            if constexpr (desc_stage_kind_of<Desc>() == desc_stage_kind::compute) {
                return operation_description_validation<Desc>::has_supported_function_operator &&
                       operation_description_validation<Desc>::has_matching_function_payload;
            } else {
                return true;
            }
        }

        template<int N>
        NPPDX_DECL_CI unsigned int count_stage_kind(const Array<PartialExecOperator, N>& stages, desc_stage_kind kind) {
            return count(stages, [kind](const PartialExecOperator& stage) { return stage.common.kind() == kind; });
        }

        // Allowlist of operators permitted to appear in repeated stage args. This
        // is deliberately an inclusion list rather than an exclusion list: any
        // operator not named here (including operators added to operator_type in
        // the future) is rejected by default. Forgetting to opt an operator in
        // surfaces as a clear compile error at the use site instead of silently
        // accepting an unsupported argument. Extend the set by OR-ing in the new
        // operator below. is_operator gracefully reports false for non-operator
        // types, so this never hard-errors on payload type parameters.
        template<class Op>
        NPPDX_DECL_CI bool is_allowed_repeated_stage_op() {
            return commondx::detail::is_operator<operator_type, operator_type::sm, Op>::value ||
                   commondx::detail::is_operator<operator_type, operator_type::tile_size, Op>::value ||
                   commondx::detail::is_operator<operator_type, operator_type::block_dim, Op>::value;
        }

        // True when every operator carried by a combined description/execution is
        // in the allowlist. Only specialized for the wrapper<Ops...> form: the
        // complete common arguments must contain both SM and TileSize.
        template<class T>
        NPPDX_DECL_CI bool all_repeated_stage_ops_allowed_impl(const T*) {
            return false;
        }

        template<template<class...> class Description, class... Ops>
        NPPDX_DECL_CI bool all_repeated_stage_ops_allowed_impl(const Description<Ops...>*) {
            return (sizeof...(Ops) > 0) && (... && is_allowed_repeated_stage_op<Ops>());
        }

        template<class RepeatedStageArgsT>
        NPPDX_DECL_CI bool all_repeated_stage_ops_allowed() {
            if constexpr (is_npp_v<RepeatedStageArgsT>) {
                return all_repeated_stage_ops_allowed_impl(static_cast<const RepeatedStageArgsT*>(nullptr));
            } else {
                return false;
            }
        }

        template<class RepeatedStageArgsT>
        NPPDX_DECL_CI bool is_supported_repeated_stage_args() {
            if constexpr (all_repeated_stage_ops_allowed<RepeatedStageArgsT>()) {
                return has_operator_v<operator_type::sm, RepeatedStageArgsT> &&
                       has_operator_v<operator_type::tile_size, RepeatedStageArgsT>;
            } else {
                return false;
            }
        }

        template<int N>
        NPPDX_DECL_CI bool validate_repeated_stage_arg_conflicts(const partial_exec_op_common&        repeated_args,
                                                                 const Array<PartialExecOperator, N>& stages) {
            return !repeated_args.block_dim.has_value() || for_all(stages, [](const PartialExecOperator& stage) {
                return !stage.common.block_dim.has_value();
            });
        }

        template<int N>
        NPPDX_DECL_CI bool validate_pipeline_managed_ops(const Array<PartialExecOperator, N>& stages) {
            return !for_any(stages, [](const PartialExecOperator& stage) {
                return stage.common.layout.memory_halo.has_value() || stage.common.layout.cumulative_halo.has_value() ||
                       stage.common.sm.has_value() || stage.common.has_block;
            });
        }

        // Ingest/compute partial ops must not carry TileSize: the pipeline input tile is fixed by common arguments
        // and every downstream tile is derived from it.
        template<int N>
        NPPDX_DECL_CI bool validate_no_explicit_tile_size_on_stage(const Array<PartialExecOperator, N>& stages) {
            return for_all(
                stages, [](const PartialExecOperator& stage) { return !stage.common.layout.nominal_size.has_value(); });
        }

        // Validates the non-exgest prefix handled by pipeline_core_composer:
        // optional leading ingest followed by compute stages or ExgestResizes, with at least one ingest or compute.
        template<int N>
        NPPDX_DECL_CI bool validate_linear_stage_sequence(const Array<PartialExecOperator, N>& stages) {
            bool seen_compute = false;
            bool seen_ingest  = false;

            for (const PartialExecOperator& stage : stages) {
                const bool is_ingest  = stage.common.kind() == desc_stage_kind::ingest;
                const bool is_compute = stage.common.kind() == desc_stage_kind::compute ||
                                        stage.common.kind() == desc_stage_kind::exgest_resize;
                if ((!is_ingest && !is_compute) || (is_ingest && (seen_compute || seen_ingest))) {
                    return false;
                }
                seen_compute = seen_compute || is_compute;
                seen_ingest  = seen_ingest || is_ingest;
            }

            // An ingest alone is valid: ingest -> exgest is a pure format change.
            return seen_compute || seen_ingest;
        }

        template<int N>
        NPPDX_DECL_CI unsigned int count_trailing_exgest_ops(const Array<PartialExecOperator, N>& stages) {
            int i = N;
            for (; i > 0 && stages[i - 1].common.kind() == desc_stage_kind::exgest; --i) {
            }
            return static_cast<unsigned int>(N - i);
        }

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_VALIDATION_HPP
