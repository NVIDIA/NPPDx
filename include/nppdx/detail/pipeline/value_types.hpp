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

#ifndef NPPDX_DETAIL_PIPELINE_VALUE_TYPES_HPP
#define NPPDX_DETAIL_PIPELINE_VALUE_TYPES_HPP

#include "nppdx/detail/decl.hpp"
#include "nppdx/detail/database/storage_config.hpp"
#include "nppdx/operators/exgest_resize.hpp"
#include "nppdx/operators/function.hpp"
#include "nppdx/operators/input_output.hpp"
#include "nppdx/operators/tile_layout.hpp"
#include "nppdx/types.hpp"
#include "nppdx/utils.hpp"

namespace nppdx {
    namespace detail {

        using Tile2 = uint2;

        using output_nominal_tile_fn_t = Tile2 (*)(Tile2);
        using storage_config_fn_t      = storage_config (*)(layout_props);

        // Stage descriptions are classified before execution details are added.
        enum class desc_stage_kind
        {
            invalid,
            ingest,
            compute,
            exgest,
            exgest_resize,
        };

        // Finalized stage kind after compute stages have been split by behavior. An ExgestResize writes the tile
        // at its position to its own image and leaves the tile unchanged for the stages after it.
        enum class stage_kind
        {
            invalid,
            ingest,
            pointwise_compute,
            stencil_compute,
            resize_compute,
            exgest,
            exgest_resize,
        };

        struct partial_layout_props {
            simple_optional<Tile2> nominal_size;
            simple_optional<Halo4> memory_halo;
            simple_optional<Halo4> cumulative_halo;
        };

        // The non-payload portion of a partial operation. Store direct optional values rather than flags so
        // callers do not need to revisit the description type to inspect stage-level configuration.
        struct partial_exec_op_common {
            partial_layout_props                    layout;
            simple_optional<input_output_direction> input_output;
            simple_optional<IngestData>             ingest_data;
            simple_optional<packing_format>         output_format;
            simple_optional<unsigned int>           sm;
            simple_optional<function>               function_tag;
            simple_optional<dim3>                   block_dim;
            bool                                    has_block;

            NPPDX_DECL_NCFHD desc_stage_kind kind() const {
                if (input_output.has_value()) {
                    switch (input_output.value()) {
                        case input_output_direction::ingest: return desc_stage_kind::ingest;
                        case input_output_direction::exgest_resize: return desc_stage_kind::exgest_resize;
                        default: return desc_stage_kind::exgest;
                    }
                }
                return function_tag.has_value() ? desc_stage_kind::compute : desc_stage_kind::invalid;
            }

            NPPDX_DECL_NCFHD bool has_valid_semantics() const {
                if (kind() == desc_stage_kind::ingest) {
                    return ingest_data.has_value() && !output_format.has_value() && !function_tag.has_value();
                }
                if (kind() == desc_stage_kind::exgest) {
                    return output_format.has_value() && !ingest_data.has_value() && !function_tag.has_value();
                }
                if (kind() == desc_stage_kind::exgest_resize) {
                    return !output_format.has_value() && !ingest_data.has_value() && !function_tag.has_value();
                }
                if (kind() == desc_stage_kind::compute) {
                    return function_tag.has_value() && !ingest_data.has_value() && !output_format.has_value();
                }
                return false;
            }
        };

        struct resize_analysis_info {
            unsigned int         input_samples;
            unsigned int         output_samples;
            interpolation_method method;
        };

        // Value representation of a user-provided partial pipeline operation. Its typed payload remains separate
        // until the operation implementation can be reconstructed generically from values.
        struct PartialExecOperator {
            partial_exec_op_common                common;
            Halo4                                 local_halo;
            output_nominal_tile_fn_t              output_nominal_tile;
            storage_config_fn_t                   get_storage_config;
            simple_optional<resize_analysis_info> resize_info;
            // ExgestResize only. resize_info stays empty for it: it starts no domain and its J:K never scales halos.
            simple_optional<ExgestResizeData> exgest_resize_info;

            NPPDX_DECL_NCFHD stage_kind kind() const {
                if (!common.has_valid_semantics()) {
                    return stage_kind::invalid;
                }
                if (common.kind() == desc_stage_kind::ingest) {
                    return stage_kind::ingest;
                }
                if (common.kind() == desc_stage_kind::exgest) {
                    return stage_kind::exgest;
                }
                if (common.kind() == desc_stage_kind::exgest_resize) {
                    return stage_kind::exgest_resize;
                }
                if (common.function_tag.value() == function::resize) {
                    return stage_kind::resize_compute;
                }
                // In-place operators declare no output storage. That does not depend on the layout, and stages
                // carry no layout of their own, so probe with a fixed one.
                return get_storage_config(layout_props {{1u, 1u}, Halo4::make_empty(), Halo4::make_empty()})
                               .output.empty()
                           ? stage_kind::pointwise_compute
                           : stage_kind::stencil_compute;
            }
        };

        // Memory-usage strategy used by execute_pipeline_stage to call the finalized operation.
        enum class stage_memory_strategy
        {
            invalid,
            ingest,
            exgest,
            exgest_resize,
            temp_buffered_compute,
            in_place_compute,
            ping_pong_compute,
        };

        NPPDX_DECL_CI stage_memory_strategy classify_stage_memory_strategy(stage_kind kind, int input_slot,
                                                                           int output_slot, int temp_slot,
                                                                           int no_storage_slot) {
            if (kind == stage_kind::ingest) {
                return (input_slot == no_storage_slot && temp_slot == no_storage_slot && output_slot != no_storage_slot)
                           ? stage_memory_strategy::ingest
                           : stage_memory_strategy::invalid;
            }

            if (kind == stage_kind::exgest) {
                return (input_slot != no_storage_slot && output_slot == no_storage_slot && temp_slot == no_storage_slot)
                           ? stage_memory_strategy::exgest
                           : stage_memory_strategy::invalid;
            }

            // An ExgestResize may have a temp.
            if (kind == stage_kind::exgest_resize) {
                return (input_slot != no_storage_slot && output_slot == no_storage_slot)
                           ? stage_memory_strategy::exgest_resize
                           : stage_memory_strategy::invalid;
            }

            if (temp_slot != no_storage_slot) {
                return (input_slot != no_storage_slot && output_slot != no_storage_slot)
                           ? stage_memory_strategy::temp_buffered_compute
                           : stage_memory_strategy::invalid;
            }

            if (input_slot == no_storage_slot || output_slot == no_storage_slot) {
                return stage_memory_strategy::invalid;
            }

            return (input_slot == output_slot) ? stage_memory_strategy::in_place_compute
                                               : stage_memory_strategy::ping_pong_compute;
        }

        NPPDX_DECL_NCFHD bool stage_kind_creates_new_domain(stage_kind kind) {
            return kind == stage_kind::resize_compute;
        }

        // Derived per-stage tile and halo flow. Operation properties stay in PartialExecOperator.
        struct pipeline_stage_flow_info {
            Tile2        input_tile;
            Tile2        output_tile;
            unsigned int output_domain;
            // Required padding in this operation's input coordinate space, including downstream work.
            Halo4 cumulative_halo;
            bool  has_temp_storage;
        };

        // Per-domain storage state. A domain is a tile coordinate space; resize creates a new one.
        struct pipeline_domain_metadata {
            Tile2                nominal_tile;
            Halo4                domain_memory_halo;
            int                  ping_slot;
            simple_optional<int> pong_slot;

            NPPDX_DECL_NCFHD bool         needs_pong() const { return pong_slot.has_value(); }
            NPPDX_DECL_NCFHD unsigned int slot_count() const { return needs_pong() ? 2u : 1u; }
        };

        inline constexpr int no_storage_slot = -1;

        // Slot indices identify typed views, not distinct allocations. Views from stages with disjoint
        // lifetimes may overlap in the common shared-memory arena.
        struct pipeline_stage_slot_metadata {
            int                   input_slot;
            int                   output_slot;
            int                   temp_slot;
            stage_memory_strategy memory_strategy;
            // A non-in-place stage flips the end used by the next input.
            bool         input_at_end       = false;
            unsigned int temp_storage_bytes = 0;
        };

        enum class stage_slot_kind
        {
            input,
            output,
            temp
        };

        // Finalized stage facts; cross-domain layout and storage queries live on PipelineComposerValue.
        struct pipeline_stage_info {
            unsigned int                          input_domain;
            stage_kind                            kind;
            pipeline_stage_slot_metadata          slot_metadata;
            Halo4                                 local_halo;
            Halo4                                 cumulative_halo;
            simple_optional<resize_analysis_info> resize_info;

            NPPDX_DECL_NCFHD bool is_compute() const {
                return kind == stage_kind::pointwise_compute || kind == stage_kind::stencil_compute ||
                       kind == stage_kind::resize_compute;
            }
            NPPDX_DECL_NCFHD unsigned int output_domain() const {
                return input_domain + static_cast<unsigned int>(stage_kind_creates_new_domain(kind));
            }
            NPPDX_DECL_NCFHD bool  preserves_tile_domain() const { return !stage_kind_creates_new_domain(kind); }
            NPPDX_DECL_NCFHD Halo4 downstream_halo() const { return cumulative_halo - local_halo; }
            NPPDX_DECL_NCFHD bool  output_at_end() const {
                return kind == stage_kind::ingest
                            ? false
                            : slot_metadata.input_at_end != (slot_metadata.output_slot != no_storage_slot &&
                                                            slot_metadata.output_slot != slot_metadata.input_slot);
            }
        };

        // Nominal geometry is distinct from the halo-padded storage extent. Byte size is supplied by
        // materialization because geometry alone does not describe the storage element type or channel count.
        struct pipeline_domain_info {
            Tile2                  nominal_tile;
            Halo4                  memory_halo;
            unsigned int           storage_bytes;
            NPPDX_DECL_NCFHD Tile2 effective_tile() const {
                return layout_props {nominal_tile, memory_halo, Halo4::make_empty()}.memory_size();
            }
        };

        template<int StageCount, int DomainCount>
        struct PipelineComposerValue {
            Array<pipeline_stage_info, StageCount>   stage_infos;
            Array<pipeline_domain_info, DomainCount> domains;
            unsigned int                             sm;
            dim3                                     suggested_block_dim;
            dim3                                     minimum_block_dim;
            unsigned int                             storage_alignment;
            unsigned int                             shared_memory_size;

            NPPDX_DECL_NCFHD unsigned int op_count() const { return stage_infos.Size; }
            NPPDX_DECL_NCFHD unsigned int domain_count() const { return domains.Size; }
            NPPDX_DECL_NCFHD unsigned int compute_count() const {
                return count(stage_infos, [](const pipeline_stage_info& stage) { return stage.is_compute(); });
            }
            NPPDX_DECL_NCFHD unsigned int ingest_count() const {
                return count(stage_infos,
                             [](const pipeline_stage_info& stage) { return stage.kind == stage_kind::ingest; });
            }
            NPPDX_DECL_NCFHD unsigned int exgest_count() const {
                return count(stage_infos,
                             [](const pipeline_stage_info& stage) { return stage.kind == stage_kind::exgest; });
            }
            NPPDX_DECL_NCFHD bool has_ingest() const {
                return for_any(stage_infos,
                               [](const pipeline_stage_info& stage) { return stage.kind == stage_kind::ingest; });
            }
            NPPDX_DECL_NCFHD bool has_exgest() const {
                return for_any(stage_infos,
                               [](const pipeline_stage_info& stage) { return stage.kind == stage_kind::exgest; });
            }
            NPPDX_DECL_NCFHD unsigned int exgest_resize_count() const {
                return count(stage_infos, [](const pipeline_stage_info& stage) {
                    return stage.kind == stage_kind::exgest_resize;
                });
            }
            NPPDX_DECL_NCFHD unsigned int terminal_stage_index() const { return op_count() - 1; }
            NPPDX_DECL_NCFHD bool         terminal_stage_is_compute() const {
                return stage_infos[terminal_stage_index()].is_compute();
            }
            NPPDX_DECL_NCFHD bool terminal_stage_is_exgest() const {
                return stage_infos[terminal_stage_index()].kind == stage_kind::exgest;
            }
            NPPDX_DECL_NCFHD Tile2 input_tile() const { return domains[0].nominal_tile; }
            NPPDX_DECL_NCFHD Tile2 output_tile() const { return domains[DomainCount - 1].nominal_tile; }
            NPPDX_DECL_NCFHD Tile2 input_tile(int i) const { return domains[stage_infos[i].input_domain].nominal_tile; }
            NPPDX_DECL_NCFHD Tile2 output_tile(int i) const {
                return domains[stage_infos[i].output_domain()].nominal_tile;
            }
            NPPDX_DECL_NCFHD Halo4 required_input_halo() const { return stage_infos[0].cumulative_halo; }
            NPPDX_DECL_NCFHD Halo4 input_halo() const { return required_input_halo(); }
            NPPDX_DECL_NCFHD layout_props flow_layout(int i) const {
                const auto& stage = stage_infos[i];
                return {input_tile(i), stage.cumulative_halo,
                        stage.is_compute() || stage.kind == stage_kind::exgest_resize ? stage.cumulative_halo
                                                                                      : Halo4::make_empty()};
            }
            NPPDX_DECL_NCFHD layout_props finalized_layout(int i) const {
                const auto& stage = stage_infos[i];
                const auto  halo  = domains[stage.input_domain].memory_halo;
                return {input_tile(i), halo,
                        stage.kind == stage_kind::exgest                                ? Halo4::make_empty()
                        : stage.is_compute() || stage.kind == stage_kind::exgest_resize ? stage.cumulative_halo
                                                                                        : halo};
            }
            NPPDX_DECL_NCFHD auto domain_effective_tiles() const {
                return domains.transform([](const pipeline_domain_info& domain) { return domain.effective_tile(); });
            }
            template<stage_slot_kind Kind>
            NPPDX_DECL_NCFHD auto stage_slots() const {
                return stage_infos.transform([](const pipeline_stage_info& stage) {
                    if constexpr (Kind == stage_slot_kind::input) {
                        return stage.slot_metadata.input_slot;
                    } else if constexpr (Kind == stage_slot_kind::output) {
                        return stage.slot_metadata.output_slot;
                    } else {
                        return stage.slot_metadata.temp_slot;
                    }
                });
            }
            NPPDX_DECL_NCFHD unsigned int aligned_bytes(unsigned int bytes) const {
                return ((bytes + storage_alignment - 1) / storage_alignment) * storage_alignment;
            }
            NPPDX_DECL_NCFHD unsigned int input_storage_offset(int i) const {
                const auto& stage = stage_infos[i];
                return stage.slot_metadata.input_at_end
                           ? shared_memory_size - aligned_bytes(domains[stage.input_domain].storage_bytes)
                           : 0;
            }
            NPPDX_DECL_NCFHD unsigned int output_storage_offset(int i) const {
                return stage_infos[i].output_at_end()
                           ? shared_memory_size - aligned_bytes(domains[stage_infos[i].output_domain()].storage_bytes)
                           : 0;
            }
            NPPDX_DECL_NCFHD unsigned int temp_storage_offset(int i) const {
                const auto& stage = stage_infos[i];
                if (!stage.slot_metadata.input_at_end) {
                    return aligned_bytes(domains[stage.input_domain].storage_bytes);
                }
                return stage.slot_metadata.output_slot == stage.slot_metadata.input_slot ||
                               stage.slot_metadata.output_slot == no_storage_slot
                           ? 0
                           : aligned_bytes(domains[stage.output_domain()].storage_bytes);
            }
        };

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_VALUE_TYPES_HPP
