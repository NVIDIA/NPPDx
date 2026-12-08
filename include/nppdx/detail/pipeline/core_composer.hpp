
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

#ifndef NPPDX_DETAIL_PIPELINE_INTERNAL_CORE_COMPOSER_HPP
#define NPPDX_DETAIL_PIPELINE_INTERNAL_CORE_COMPOSER_HPP

#include "nppdx/detail/pipeline/analysis.hpp"
#include "nppdx/detail/pipeline/op_assembler.hpp"
#include "nppdx/detail/pipeline/storage_utils.hpp"
#include "nppdx/traits/nppdx_traits.hpp"

namespace nppdx {
    namespace detail {
        namespace pipeline_detail = ::nppdx::detail;

        // PartialOps contains the non-exgest core: optional ingest followed by compute operations.
        template<class PipelineArgsT, class... PartialOps>
        struct pipeline_core_composer {
        private:
            using assembler                          = pipeline_detail::core_op_assembler<PipelineArgsT, PartialOps...>;
            NPPDX_DECL_SC const auto& operator_value = assembler::operator_value;
            NPPDX_DECL_SC const auto& analysis       = assembler::analysis;

            static_assert(pipeline_detail::validate_linear_stage_sequence(operator_value.stages),
                          "Pipeline needs at least one ingest or compute stage; an ingest, if present, must be "
                          "first");

            NPPDX_DECL_SC unsigned int ingest_count_internal  = analysis.ingest_count();
            NPPDX_DECL_SC unsigned int op_count_internal      = analysis.op_count;
            NPPDX_DECL_SC unsigned int compute_count_internal = analysis.compute_count();
            NPPDX_DECL_SC unsigned int domain_count_internal  = analysis.domain_count();

            static_assert(pipeline_detail::validate_no_explicit_tile_size_on_stage(operator_value.stages),
                          "Ingest/compute partial ops must not include TileSize: the pipeline input tile comes from "
                          "the common pipeline arguments and every downstream tile is derived from it");

            // The final domain's tile origin comes from the last resize. Every earlier resize must use whole cell
            // clusters, so the last one sees its input tiles at multiples of their size.
            NPPDX_DECL_SC tile_origin_props resize_tile_origin(unsigned int i) {
                namespace rs     = backend::resize;
                const auto  info = operator_value.stages[i].resize_info.value();
                const uint2 cell = resize_cell_size();
                return {analysis.stage_flow_infos[i].input_tile,
                        rs::resize_cell_cluster_source(cell, info.input_samples, info.output_samples),
                        rs::resize_cell_cluster(cell, info.output_samples)};
            }

            NPPDX_DECL_SC bool is_shingled(const tile_origin_props& origin) {
                return origin.step.x != 0 &&
                       (origin.stride.x % origin.step.x != 0 || origin.stride.y % origin.step.y != 0);
            }

            NPPDX_DECL_SC tile_origin_props make_final_tile_origin() {
                tile_origin_props origin = {};
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    if (operator_value.stages[i].resize_info.has_value()) {
                        origin = resize_tile_origin(i);
                    }
                }
                return origin;
            }

            NPPDX_DECL_SC bool only_last_resize_is_shingled() {
                bool shingled_seen = false;
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    if (operator_value.stages[i].resize_info.has_value()) {
                        if (shingled_seen) {
                            return false;
                        }
                        shingled_seen = is_shingled(resize_tile_origin(i));
                    }
                }
                return true;
            }

            static_assert(only_last_resize_is_shingled(),
                          "Only the last resize in a pipeline may use a tile that is not whole resize cell clusters");

            NPPDX_DECL_SC bool resize_and_exgest_resize_are_not_mixed() {
                bool has_resize        = false;
                bool has_exgest_resize = false;
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    has_resize = has_resize || operator_value.stages[i].kind() == stage_kind::resize_compute;
                    has_exgest_resize =
                        has_exgest_resize || operator_value.stages[i].kind() == stage_kind::exgest_resize;
                }
                return !(has_resize && has_exgest_resize);
            }

            static_assert(resize_and_exgest_resize_are_not_mixed(),
                          "A pipeline cannot combine a compute Resize with an ExgestResize");

            NPPDX_DECL_SC tile_origin_props final_tile_origin_value = make_final_tile_origin();

            // Effective tile is the shared-memory footprint for a domain: nominal tile plus finalized halo.
            NPPDX_DECL_SC pipeline_detail::Tile2 domain_effective_tile_value(unsigned int domain) {
                return layout_props {analysis.storage_plan.domains[domain].nominal_tile,
                                     analysis.storage_plan.domains[domain].domain_memory_halo, Halo4::make_empty()}
                    .memory_size();
            }

            // Domain storages are homogeneous so they can share one storage planning path.
            // This is a current pipeline limitation rather than a public API contract.
            using representative_storage_t =
                NPPDX_STD::tuple_element_t<0, inputs_of_t<typename assembler::template op_exec_t<0>>>;
            using representative_channel_slice_t                 = typename representative_storage_t::ChannelSliceType;
            using representative_value_type                      = typename representative_channel_slice_t::value_type;
            NPPDX_DECL_SC unsigned int representative_alignment  = representative_channel_slice_t::alignment;
            NPPDX_DECL_SC unsigned int representative_value_size = sizeof(representative_value_type);
            NPPDX_DECL_SC unsigned int representative_num_channels = representative_storage_t::num_channels;

            template<class StorageType>
            NPPDX_DECL_SC bool storage_representation_matches_reference() {
                if constexpr (NPPDX_STD::is_same_v<StorageType, void>) {
                    return true;
                } else {
                    return NPPDX_STD::is_same_v<typename StorageType::ChannelSliceType::value_type,
                                                representative_value_type> &&
                           (StorageType::ChannelSliceType::alignment == representative_alignment) &&
                           (StorageType::num_channels == representative_num_channels);
                }
            }

            template<unsigned int I>
            NPPDX_DECL_SC bool stage_storage_representation_matches() {
                using stage_exec_t     = typename assembler::template op_exec_t<I>;
                using input_storage_t  = pipeline_detail::first_tuple_element_or_void_t<inputs_of_t<stage_exec_t>>;
                using output_storage_t = pipeline_detail::first_tuple_element_or_void_t<outputs_of_t<stage_exec_t>>;
                return storage_representation_matches_reference<input_storage_t>() &&
                       storage_representation_matches_reference<output_storage_t>();
            }

            template<unsigned int... Is>
            NPPDX_DECL_SC bool validate_stage_storage_representations(
                NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                return (true && ... && stage_storage_representation_matches<Is>());
            }

            static_assert(
                validate_stage_storage_representations(
                    NPPDX_STD::make_integer_sequence<unsigned int, op_count_internal> {}),
                "pipeline_composer currently requires all pipeline-managed shared-memory storages to use the same "
                "value_type, alignment, and num_channels; mixed storage representations are not supported");

            template<class StorageType>
            NPPDX_DECL_SC unsigned int storage_alignment_or_one() {
                if constexpr (NPPDX_STD::is_same_v<StorageType, void>) {
                    return 1u;
                } else {
                    return StorageType::ChannelSliceType::alignment;
                }
            }

            template<unsigned int I>
            NPPDX_DECL_SC unsigned int stage_temp_storage_alignment() {
                return storage_alignment_or_one<typename assembler::template stage_temp_storage_t<I>>();
            }

            template<unsigned int... Is>
            NPPDX_DECL_SC unsigned int compute_materialized_storage_alignment(
                NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                return shared_memory::detail::max_alignment(representative_alignment,
                                                            stage_temp_storage_alignment<Is>()...);
            }

            NPPDX_DECL_SC unsigned int materialized_storage_alignment = compute_materialized_storage_alignment(
                NPPDX_STD::make_integer_sequence<unsigned int, op_count_internal> {});

            // Materialized domain storage type after analysis has fixed the tile extent.
            template<unsigned int D>
            struct domain_storage_impl {
            private:
                static_assert(D < domain_count_internal, "Pipeline domain_storage index out of range");
                NPPDX_DECL_SC pipeline_detail::Tile2 effective_tile = domain_effective_tile_value(D);

            public:
                using channel_slice_type = shared_memory::ChannelSlice<representative_value_type, effective_tile.x,
                                                                       effective_tile.y, representative_alignment>;
                using type               = shared_memory::TileStorage<channel_slice_type, representative_num_channels>;
            };

            NPPDX_DECL_SC unsigned int domain_storage_bytes_value(unsigned int domain) {
                const pipeline_detail::Tile2 effective_tile = domain_effective_tile_value(domain);
                return shared_memory::compute_channels_storage(effective_tile.x, effective_tile.y,
                                                               representative_num_channels, representative_value_size,
                                                               representative_alignment);
            }

            // Domains that ping-pong expose two typed views; all others expose one.
            template<unsigned int Domain>
            using domain_storage_views_t = NPPDX_STD::conditional_t<
                analysis.storage_plan.domains[Domain].needs_pong(),
                pipeline_detail::storage_pair_tuple_t<typename domain_storage_impl<Domain>::type>,
                pipeline_detail::storage_single_tuple_t<typename domain_storage_impl<Domain>::type>>;

            template<unsigned int I>
            using output_domain_storage_views_t = domain_storage_views_t<analysis.stage_flow_infos[I].output_domain>;

            template<unsigned int I>
            using op_temp_storage_views_t =
                pipeline_detail::storage_single_tuple_t<typename assembler::template stage_temp_storage_t<I>>;

            // Additional typed views exposed by a stage: optional temp plus optional new output domain.
            template<unsigned int I>
            using created_domain_storage_views_t =
                NPPDX_STD::conditional_t<analysis.creates_new_domain(I), output_domain_storage_views_t<I>,
                                         NPPDX_STD::tuple<>>;

            template<unsigned int I>
            using op_storage_views_t =
                pipeline_detail::tuple_concat_t<op_temp_storage_views_t<I>, created_domain_storage_views_t<I>>;

            template<unsigned int I>
            NPPDX_DECL_SC unsigned int stage_temp_bytes() {
                using storage_t = typename assembler::template stage_temp_storage_t<I>;
                if constexpr (NPPDX_STD::is_same_v<storage_t, void>) {
                    return 0;
                } else {
                    return storage_t::required_bytes();
                }
            }

            template<unsigned int... Ds>
            NPPDX_DECL_SC auto make_domain_infos(NPPDX_STD::integer_sequence<unsigned int, Ds...>) {
                return Array<pipeline_domain_info, domain_count_internal> {{pipeline_domain_info {
                    analysis.storage_plan.domains[Ds].nominal_tile,
                    analysis.storage_plan.domains[Ds].domain_memory_halo, domain_storage_bytes_value(Ds)}...}};
            }

            template<unsigned int... Is>
            NPPDX_DECL_SC auto make_arena_stage_infos(NPPDX_STD::integer_sequence<unsigned int, Is...>) {
                auto                                         result = analysis.stage_infos(operator_value.stages);
                const Array<unsigned int, op_count_internal> temp_bytes {{stage_temp_bytes<Is>()...}};
                bool                                         input_at_end = false;
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    result[i].slot_metadata.input_at_end       = input_at_end;
                    result[i].slot_metadata.temp_storage_bytes = temp_bytes[i];
                    input_at_end                               = result[i].output_at_end();
                }
                return result;
            }

            // Linear stages need only their live input, distinct output, and optional temporary storage.
            // Anchor successive non-in-place outputs at alternating ends; reserve the middle for temp.
            // Padding every span to the common alignment keeps both ends and the middle aligned.
            NPPDX_DECL_SC unsigned int compute_shared_memory_size_value() {
                unsigned int maximum = 0;
                for (const auto& stage : stage_infos) {
                    const auto&  slots = stage.slot_metadata;
                    unsigned int bytes = 0;
                    if (slots.input_slot != ::nppdx::detail::no_storage_slot) {
                        bytes += shared_memory::detail::round_up(domain_infos[stage.input_domain].storage_bytes,
                                                                 materialized_storage_alignment);
                    }
                    if (slots.output_slot != ::nppdx::detail::no_storage_slot &&
                        slots.output_slot != slots.input_slot) {
                        bytes += shared_memory::detail::round_up(domain_infos[stage.output_domain()].storage_bytes,
                                                                 materialized_storage_alignment);
                    }
                    bytes += shared_memory::detail::round_up(slots.temp_storage_bytes, materialized_storage_alignment);
                    maximum = maximum < bytes ? bytes : maximum;
                }
                return maximum;
            }

            template<class IndexSeq>
            struct materialized_storage_tuple_from_indices;

            template<unsigned int... Is>
            struct materialized_storage_tuple_from_indices<NPPDX_STD::integer_sequence<unsigned int, Is...>> {
                // Domain 0 is always materialized first; later domains appear at the stage that creates them.
                using type = pipeline_detail::tuple_concat_t<domain_storage_views_t<0>, op_storage_views_t<Is>...>;
            };

        public:
            NPPDX_DECL_SC unsigned int op_count      = op_count_internal;
            NPPDX_DECL_SC unsigned int compute_count = compute_count_internal;
            NPPDX_DECL_SC unsigned int ingest_count  = ingest_count_internal;
            NPPDX_DECL_SC bool         has_ingest    = ingest_count_internal == 1;
            NPPDX_DECL_SC uint2        input_tile    = analysis.storage_plan.domains[0].nominal_tile;
            NPPDX_DECL_SC uint2 output_tile = analysis.storage_plan.domains[domain_count_internal - 1].nominal_tile;
            // Stage 0's cumulative halo is by construction the halo the kernel must pad the input tile with
            NPPDX_DECL_SC Halo4        required_input_halo   = analysis.stage_flow_infos[0].cumulative_halo;
            NPPDX_DECL_SC tile_origin_props final_tile_origin = final_tile_origin_value;
            // Tiles of the final domain overlap their neighbors.
            NPPDX_DECL_SC bool output_is_shingled = is_shingled(final_tile_origin_value);
            NPPDX_DECL_SC unsigned int domain_count          = domain_count_internal;
            NPPDX_DECL_SC int          no_storage_slot_value = pipeline_detail::no_storage_slot;

            template<unsigned int I>
            using op_desc = typename assembler::template op_desc_t<I>;

            template<unsigned int I>
            using op_exec = typename assembler::template op_exec_t<I>;

            template<unsigned int D>
            using domain_storage = typename domain_storage_impl<D>::type;

            template<unsigned int I>
            using edge_storage = domain_storage<analysis.stage_flow_infos[I].output_domain>;

            template<unsigned int I>
            using stage_temp_storage = typename assembler::template stage_temp_storage_t<I>;

            template<unsigned int D>
            NPPDX_DECL_SC Halo4 domain_halo() {
                static_assert(D < domain_count_internal, "Pipeline domain halo index out of range");
                return analysis.storage_plan.domains[D].domain_memory_halo;
            }

            // Keep one assembled array per kind of metadata. Analysis retains only planner state.
            NPPDX_DECL_SC auto stage_infos =
                make_arena_stage_infos(NPPDX_STD::make_integer_sequence<unsigned int, op_count_internal> {});
            NPPDX_DECL_SC auto domain_infos =
                make_domain_infos(NPPDX_STD::make_integer_sequence<unsigned int, domain_count_internal> {});
            NPPDX_DECL_SC unsigned int storage_alignment = materialized_storage_alignment;

            // Slot the trailing exgest stages must read from: the output_slot of the
            // last core operation, which is by construction the slot holding the
            // final pipeline output for the final domain.
            // An ExgestResize writes no slot; after one, the final output is the slot it read.
            NPPDX_DECL_SC int final_domain_slot =
                analysis.storage_plan.stages[op_count_internal - 1].output_slot != pipeline_detail::no_storage_slot
                    ? analysis.storage_plan.stages[op_count_internal - 1].output_slot
                    : analysis.storage_plan.stages[op_count_internal - 1].input_slot;

            using materialized_storage_tuple = typename materialized_storage_tuple_from_indices<
                NPPDX_STD::make_integer_sequence<unsigned int, op_count_internal>>::type;

            NPPDX_DECL_SC unsigned int shared_memory_size = compute_shared_memory_size_value();

            // Each stage's input, distinct output and temp must occupy disjoint ranges of the arena.
            NPPDX_DECL_SC bool stage_storage_ranges_are_disjoint() {
                const PipelineComposerValue<int(op_count_internal), int(domain_count_internal)> storage_metadata {
                    stage_infos, domain_infos, 0u, dim3 {}, dim3 {}, storage_alignment, shared_memory_size};
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    const auto&  stage    = stage_infos[i];
                    const auto&  slots    = stage.slot_metadata;
                    unsigned int begin[3] = {};
                    unsigned int end[3]   = {};
                    unsigned int count    = 0;
                    if (slots.input_slot != pipeline_detail::no_storage_slot) {
                        begin[count] = storage_metadata.input_storage_offset(i);
                        end[count]   = begin[count] + domain_infos[stage.input_domain].storage_bytes;
                        ++count;
                    }
                    if (slots.output_slot != pipeline_detail::no_storage_slot &&
                        slots.output_slot != slots.input_slot) {
                        begin[count] = storage_metadata.output_storage_offset(i);
                        end[count]   = begin[count] + domain_infos[stage.output_domain()].storage_bytes;
                        ++count;
                    }
                    if (slots.temp_slot != pipeline_detail::no_storage_slot) {
                        begin[count] = storage_metadata.temp_storage_offset(i);
                        end[count]   = begin[count] + slots.temp_storage_bytes;
                        ++count;
                    }
                    for (unsigned int a = 0; a < count; ++a) {
                        if (end[a] > shared_memory_size) {
                            return false;
                        }
                        for (unsigned int b = a + 1; b < count; ++b) {
                            if (begin[a] < end[b] && begin[b] < end[a]) {
                                return false;
                            }
                        }
                    }
                }
                return true;
            }

            static_assert(stage_storage_ranges_are_disjoint(),
                          "A stage's input, output and temp storage must not overlap in shared memory");

            // slot must index materialized_storage_tuple; slicing generates valid indices from its tuple size.
            NPPDX_DECL_SC unsigned int storage_slot_offset(int slot) {
                // Construct the query value for this constexpr calculation rather than storing duplicate arrays.
                const PipelineComposerValue<int(op_count_internal), int(domain_count_internal)> storage_metadata {
                    stage_infos, domain_infos, 0u, dim3 {}, dim3 {}, storage_alignment, shared_memory_size};
                for (unsigned int i = 0; i < op_count_internal; ++i) {
                    const auto& slots = stage_infos[i].slot_metadata;
                    if (slots.input_slot == slot) {
                        return storage_metadata.input_storage_offset(i);
                    }
                    if (slots.output_slot == slot) {
                        return storage_metadata.output_storage_offset(i);
                    }
                    if (slots.temp_slot == slot) {
                        return storage_metadata.temp_storage_offset(i);
                    }
                }
                return 0;
            }

            template<NPPDX_STD::size_t... Is>
            NPPDX_DECL_SFD materialized_storage_tuple
            slice_materialized_storage_impl(unsigned char* smem, NPPDX_STD::index_sequence<Is...>) {
                // These are views over a reused arena. A view's contents are valid only until later stages
                // overwrite that region. Manual branch preservation uses slice_into_tile_storage instead.
                return materialized_storage_tuple {
                    NPPDX_STD::tuple_element_t<Is, materialized_storage_tuple>::from_memory(
                        smem + storage_slot_offset(static_cast<int>(Is)))...};
            }

            NPPDX_DECL_SFD materialized_storage_tuple slice_materialized_storage(unsigned char* smem) {
                return slice_materialized_storage_impl(
                    smem, NPPDX_STD::make_index_sequence<NPPDX_STD::tuple_size_v<materialized_storage_tuple>> {});
            }
        };
    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_INTERNAL_CORE_COMPOSER_HPP
