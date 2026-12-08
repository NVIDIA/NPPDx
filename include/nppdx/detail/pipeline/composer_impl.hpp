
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

#ifndef NPPDX_DETAIL_PIPELINE_COMPOSER_IMPL_HPP
#define NPPDX_DETAIL_PIPELINE_COMPOSER_IMPL_HPP

#include "nppdx/detail/pipeline/lowering.hpp"
#include "nppdx/detail/pipeline/op_assembler.hpp"
#include "nppdx/detail/pipeline/core_composer.hpp"
#include "nppdx/detail/pipeline/validation.hpp"
#include "nppdx/detail/pipeline/value_types.hpp"

namespace nppdx {
    namespace detail {
        namespace pipeline {
            template<class PipelineArgsT, class... PartialOps>
            struct composer_impl {
            private:
                static_assert(
                    is_supported_repeated_stage_args<PipelineArgsT>(),
                    "pipeline_composer requires common arguments containing SM<...>, TileSize<...>, and optional "
                    "BlockDim<...> as its first template argument");

                static_assert(sizeof...(PartialOps) > 0, "pipeline_composer requires at least one operation");

                NPPDX_DECL_SC auto operator_value_internal = get_pipeline_operator<PipelineArgsT, PartialOps...>();

                static_assert(validate_pipeline_managed_ops(operator_value_internal.stages),
                              "Pipeline partial ops must not include SM, Block, MemoryHalo, or CumulativeHalo");
                static_assert((!has_operator_v<operator_type::tile_origin, PartialOps> && ...),
                              "Pipeline partial ops must not include TileOrigin; the composer sets it");
                static_assert(validate_repeated_stage_arg_conflicts(operator_value_internal.repeated_stage_args,
                                                                    operator_value_internal.stages),
                              "Stage-local BlockDim conflicts with common pipeline arguments; keep BlockDim either "
                              "pipeline-wide or per-stage");

                // Supported pipeline shape:
                //   ingest? -> (compute | exgest_resize)* -> exgest*
                // There may be at most one optional leading ingest stage and zero or more trailing exgest stages;
                // at least one ingest or compute stage is required. ExgestResizes may sit anywhere after the ingest;
                // they are core stages.
                using all_ops_list =
                    commondx::type_list<PartialOps...>; // List of all operations, including ingest and exgest.

                NPPDX_DECL_SC unsigned int op_count_internal = sizeof...(PartialOps);
                NPPDX_DECL_SC unsigned int total_exgest_count_for_validation =
                    count_stage_kind(operator_value_internal.stages, desc_stage_kind::exgest);
                // Number of exgest operations in the trailing suffix.
                NPPDX_DECL_SC unsigned int trailing_exgest_count =
                    count_trailing_exgest_ops(operator_value_internal.stages);
                // Core operations are the optional leading ingest and all compute operations, excluding trailing exgests.
                NPPDX_DECL_SC unsigned int core_op_count = op_count_internal - trailing_exgest_count;

                static_assert(
                    total_exgest_count_for_validation == trailing_exgest_count,
                    "Exgest operations must form a trailing suffix in pipeline_composer"); // Non-trailing exgest operations are not supported.
                static_assert(core_op_count > 0, "pipeline_composer requires at least one core operation");

                // The core composer handles core operations. Trailing exgest stages are appended below because they do
                // not participate in halo back-propagation.
                using core_impl = typename make_core_composer_from_indices<
                    PipelineArgsT, all_ops_list, NPPDX_STD::make_integer_sequence<unsigned int, core_op_count>>::type;

                using assembler =
                    op_assembler<PipelineArgsT, all_ops_list, core_impl, core_op_count, op_count_internal>;
                using launch_input_exec_t  = typename assembler::launch_input_exec_t;
                using launch_output_exec_t = typename assembler::launch_output_exec_t;

                template<unsigned int I>
                using assembled_op_desc_t = typename assembler::template op_desc_t<I>;

                template<unsigned int I>
                using assembled_op_exec_t = typename assembler::template op_exec_t<I>;

                template<unsigned int I>
                NPPDX_DECL_SC bool exgest_tile_matches_final_output() {
                    constexpr auto exgest_stage = operator_value_internal.stages[core_op_count + I];
                    return !exgest_stage.common.layout.nominal_size.has_value() ||
                           all(exgest_stage.common.layout.nominal_size.value() == core_impl::output_tile);
                }

                template<unsigned int... Is>
                NPPDX_DECL_SC bool validate_all_exgest_tiles(NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                    return (true && ... && exgest_tile_matches_final_output<Is>());
                }
                // Validation check, the tile size of exgest operations must match the final compute output tile.
                static_assert(
                    validate_all_exgest_tiles(NPPDX_STD::make_integer_sequence<unsigned int, trailing_exgest_count> {}),
                    "Explicit TileSize on exgest stages must match the final compute output tile");

                NPPDX_DECL_SC int final_domain_slot = core_impl::final_domain_slot;

                // Synthetic metadata for each trailing exgest, wired to the final domain storage.
                NPPDX_DECL_SC pipeline_stage_info make_exgest_stage_info() {
                    return pipeline_stage_info {
                        assembler::final_domain_index,
                        stage_kind::exgest,
                        pipeline_stage_slot_metadata {final_domain_slot, core_impl::no_storage_slot_value,
                                                      core_impl::no_storage_slot_value, stage_memory_strategy::exgest,
                                                      core_impl::stage_infos[core_op_count - 1].output_at_end(), 0u},
                        Halo4::make_empty(),
                        Halo4::make_empty(),
                        {},
                    };
                }

                NPPDX_DECL_SC Array<pipeline_stage_info, op_count_internal> make_full_stage_infos() {
                    Array<pipeline_stage_info, op_count_internal> result = {};
                    for (unsigned int i = 0; i < op_count_internal; ++i) {
                        result[i] = (i < core_op_count) ? core_impl::stage_infos[i] : make_exgest_stage_info();
                    }
                    return result;
                }

                // ExgestResizes loop over their output cells with whatever threads exist, so they do not vote: a
                // downscale has few output cells and would otherwise starve every other stage.
                template<unsigned int... Is>
                NPPDX_DECL_SC dim3 compute_minimum_block_dim(NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                    dim3 result = assembled_op_exec_t<0>::block_dim;
                    ((result = operator_value_internal.stages[Is].kind() == stage_kind::exgest_resize
                                   ? result
                                   : min_dim3(result, assembled_op_exec_t<Is>::block_dim)),
                     ...);
                    return result;
                }

                template<unsigned int I, bool IsCoreOp>
                struct stage_temp_storage_selector {
                    using type = typename core_impl::template stage_temp_storage<I>;
                };

                template<unsigned int I>
                struct stage_temp_storage_selector<I, false> {
                    static_assert(I < op_count_internal, "pipeline_composer::stage_temp_storage index out of range");
                    // Exgest stages do not own pipeline-managed temporary storage.
                    using type = void;
                };

                template<unsigned int I>
                using stage_temp_storage_impl = stage_temp_storage_selector<I, (I < core_op_count)>;

                // Shingled output tiles overlap, so only the input tiles count the grid.
                NPPDX_DECL_SC bool launch_uses_input_geometry_value =
                    core_impl::output_is_shingled || all(core_impl::output_tile <= core_impl::input_tile);
                NPPDX_DECL_SC dim3 suggested_block_dim_value =
                    launch_uses_input_geometry_value ? launch_input_exec_t::block_dim : launch_output_exec_t::block_dim;
                NPPDX_DECL_SC dim3 minimum_block_dim_value =
                    compute_minimum_block_dim(NPPDX_STD::make_integer_sequence<unsigned int, op_count_internal> {});

                NPPDX_DECL_SC auto make_composer_value() {
                    return PipelineComposerValue<int(op_count_internal), int(core_impl::domain_count)> {
                        make_full_stage_infos(),       core_impl::domain_infos, operator_value_internal.pipeline_sm(),
                        suggested_block_dim_value,     minimum_block_dim_value, core_impl::storage_alignment,
                        core_impl::shared_memory_size,
                    };
                }

            public:
                // Composed metadata after analysis and operator assembly, including finalized stage layouts,
                // domain storage slots, launch geometry, and total shared-memory size.
                NPPDX_DECL_SC PipelineComposerValue<int(op_count_internal), int(core_impl::domain_count)> value =
                    make_composer_value();

                NPPDX_DECL_SC unsigned int op_count                  = value.op_count();
                NPPDX_DECL_SC unsigned int compute_count             = value.compute_count();
                NPPDX_DECL_SC unsigned int ingest_count              = value.ingest_count();
                NPPDX_DECL_SC unsigned int exgest_count              = value.exgest_count();
                NPPDX_DECL_SC unsigned int exgest_resize_count       = value.exgest_resize_count();
                NPPDX_DECL_SC bool         has_ingest                = value.has_ingest();
                NPPDX_DECL_SC bool         has_exgest                = value.has_exgest();
                NPPDX_DECL_SC unsigned int pipeline_sm               = value.sm;
                NPPDX_DECL_SC unsigned int terminal_stage_index      = value.terminal_stage_index();
                NPPDX_DECL_SC bool         terminal_stage_is_compute = value.terminal_stage_is_compute();
                NPPDX_DECL_SC bool         terminal_stage_is_exgest  = value.terminal_stage_is_exgest();
                NPPDX_DECL_SC uint2        input_tile                = value.input_tile();
                NPPDX_DECL_SC uint2        output_tile               = value.output_tile();
                NPPDX_DECL_SC Halo4        required_input_halo       = value.required_input_halo();
                NPPDX_DECL_SC Halo4        input_halo                = value.input_halo();
                NPPDX_DECL_SC unsigned int domain_count              = value.domain_count();
                // Use the larger geometry so one launch covers every domain touched by the pipeline.
                NPPDX_DECL_SC bool launch_uses_input_geometry = launch_uses_input_geometry_value;
                NPPDX_DECL_SC dim3 suggested_block_dim        = value.suggested_block_dim;
                NPPDX_DECL_SC dim3 minimum_block_dim          = value.minimum_block_dim;

                template<unsigned int I>
                using description = assembled_op_desc_t<I>;

                template<unsigned int I>
                using execution = assembled_op_exec_t<I>;

                template<unsigned int D>
                using domain_storage = typename core_impl::template domain_storage<D>;

                NPPDX_DECL_SC auto domain_effective_tiles = value.domain_effective_tiles();

                template<unsigned int I>
                using stage_temp_storage = typename stage_temp_storage_impl<I>::type;

                NPPDX_DECL_SCI dim3 calculate_launch_grid_dim(uint2 input_size, uint2 output_size) {
                    return launch_uses_input_geometry
                               ? launch_input_exec_t::calculate_grid_dim(static_cast<int>(input_size.x),
                                                                         static_cast<int>(input_size.y))
                               : launch_output_exec_t::calculate_grid_dim(static_cast<int>(output_size.x),
                                                                          static_cast<int>(output_size.y));
                }

                // SFINAE overload for types with a selected_size() member function, including pipeline_input.
                template<class Input, class = decltype(NPPDX_STD::declval<const Input&>().selected_size())>
                NPPDX_DECL_SCI dim3 calculate_launch_grid_dim(const Input& input, uint2 output_size) {
                    return calculate_launch_grid_dim(uint2(input.selected_size()), output_size);
                }

                NPPDX_DECL_SC auto stage_infos = value.stage_infos;

                NPPDX_DECL_SC unsigned int shared_memory_size = value.shared_memory_size;
            };
        } // namespace pipeline
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_COMPOSER_IMPL_HPP
