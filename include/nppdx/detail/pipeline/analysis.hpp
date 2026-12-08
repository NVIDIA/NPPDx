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

#ifndef NPPDX_DETAIL_PIPELINE_ANALYSIS_HPP
#define NPPDX_DETAIL_PIPELINE_ANALYSIS_HPP

#include "nppdx/detail/pipeline/lowering.hpp"
#include "nppdx/detail/pipeline/validation.hpp"
#include "nppdx/detail/pipeline/value_types.hpp"

namespace nppdx {
    namespace detail {

        // The only template parameter fixes array capacities. Tiles, halo propagation, domain transitions,
        // and logical view assignment depend exclusively on the supplied values and can run at runtime.
        template<int CoreOpCount>
        struct pipeline_value_analysis {
            static_assert(CoreOpCount > 0, "Pipeline analysis requires at least one stage");
            NPPDX_DECL_SC unsigned int op_count = CoreOpCount;
            // A stage can create at most one domain. Only domain_count entries are active.
            NPPDX_DECL_SC unsigned int domain_capacity = CoreOpCount + 1;

            struct pipeline_storage_plan {
                Array<pipeline_domain_metadata, domain_capacity> domains;
                Array<pipeline_stage_slot_metadata, op_count>    stages;
            };

            Array<pipeline_stage_flow_info, op_count> stage_flow_infos {};
            pipeline_storage_plan                     storage_plan {};

            template<int N>
            friend NPPDX_DECL_CI pipeline_value_analysis<N> analyze_pipeline(const PipelineOperator<N>& value);

            NPPDX_DECL_CI unsigned int domain_count() const {
                return stage_flow_infos[op_count - 1].output_domain + 1u;
            }

            NPPDX_DECL_CI unsigned int input_domain(unsigned int i) const {
                return input_domain_at(stage_flow_infos, i);
            }

            NPPDX_DECL_CI bool creates_new_domain(unsigned int i) const {
                return stage_flow_infos[i].output_domain != input_domain(i);
            }

            NPPDX_DECL_CI unsigned int ingest_count() const {
                return count(storage_plan.stages, [](const pipeline_stage_slot_metadata& slots) {
                    return slots.memory_strategy == stage_memory_strategy::ingest;
                });
            }

            // A validated core contains only ingest and compute operations.
            NPPDX_DECL_CI unsigned int compute_count() const { return op_count - ingest_count(); }

        private:
            NPPDX_DECL_SC unsigned int input_domain_at(const Array<pipeline_stage_flow_info, op_count>& stages,
                                                       unsigned int                                     i) {
                return i > 0 ? stages[i - 1].output_domain : 0u;
            }

            NPPDX_DECL_SC Array<pipeline_stage_flow_info, op_count> make_stage_flow_infos(
                const PipelineOperator<CoreOpCount>& value) {
                const auto&                               partial_ops = value.stages;
                Array<pipeline_stage_flow_info, op_count> result      = {};

                Tile2        current_input_tile = value.input_nominal_tile();
                unsigned int current_domain     = 0u;

                // Forward pass: derive nominal input/output tiles and domain transitions.
                for (unsigned int i = 0; i < op_count; ++i) {
                    const PartialExecOperator& stage       = partial_ops[i];
                    const Tile2                output_tile = stage.output_nominal_tile(current_input_tile);

                    result[i] = pipeline_stage_flow_info {
                        current_input_tile,
                        output_tile,
                        current_domain + static_cast<unsigned int>(stage_kind_creates_new_domain(stage.kind())),
                        Halo4::make_empty(),
                        false,
                    };

                    current_input_tile = output_tile;
                    current_domain     = result[i].output_domain;
                }

                Halo4 next_cumulative = Halo4::make_empty();
                // Backward pass: accumulate the halo required by downstream stages. An ExgestResize and the stages
                // after it read the same tile, so it takes the larger of its own halo and the downstream one.
                for (unsigned int reverse_i = op_count; reverse_i > 0; --reverse_i) {
                    const unsigned int i   = reverse_i - 1;
                    const Halo4 downstream = apply_resize_backprop_halo(next_cumulative, partial_ops[i].resize_info);
                    Halo4       cumulative = Halo4::make_empty();
                    if (partial_ops[i].exgest_resize_info.has_value()) {
                        const ExgestResizeData info = partial_ops[i].exgest_resize_info.value();
                        const uint2            cell = get_cell_config(int(value.pipeline_sm()), info).size;
                        cumulative = Halo4::max_of(resize_halo(info.resize, result[i].input_tile, cell), downstream);
                    } else {
                        // Ingest stages always have zero local_halo, so this works for both ingest and compute.
                        cumulative = stage_read_halo(partial_ops[i].local_halo, partial_ops[i].resize_info,
                                                     result[i].input_tile) +
                                     downstream;
                    }

                    result[i].cumulative_halo = cumulative;
                    next_cumulative           = cumulative;
                }

                return result;
            }

        private:
            // ----------------------------------------------------------------------
            // Storage-plan construction overview
            //
            // The pipeline storage plan is built in three sequential passes,
            // implemented by the three functions below and orchestrated by
            // analyze_pipeline():
            //
            // 1) initialize_domain_metadata():
            //    For every domain compute the nominal_tile, domain_memory_halo, and
            //    whether the domain needs double buffering (the "ping-pong" buffer)
            //    because some same-domain compute stage cannot run in-place.
            //
            // 2) assign_materialized_slots():
            //    Reserve logical tuple view indices in the materialized storage
            //    tuple: one typed view per domain (plus a second pong view when needed)
            //    and one slot per stage that requires temporary storage.
            //
            // 3) assign_stage_slots():
            //    Now that every slot has a fixed index, walk the stages forward
            //    and wire each stage's input_slot / output_slot to the
            //    appropriate ping/pong/temp slots, taking into account stage kind
            //    (ingest, ping-pong, in-place pointwise, domain-creating, etc.).
            //    The output_slot of the last stage is what trailing exgest stages
            //    read from (see composer_impl::final_domain_slot).
            // ----------------------------------------------------------------------

            // Domains are visited in order by a linear pipeline, so each domain's first consumer supplies
            // its nominal tile and memory halo. A single pass also detects same-domain stencil buffering.
            NPPDX_DECL_SC void initialize_domain_metadata(
                const Array<pipeline_stage_flow_info, op_count>&  stage_flow_infos,
                const Array<PartialExecOperator, op_count>&       partial_ops,
                Array<pipeline_domain_metadata, domain_capacity>& domains) {
                unsigned int current_domain = 0;
                domains[0]                  = pipeline_domain_metadata {
                    stage_flow_infos[0].input_tile,
                    stage_flow_infos[0].cumulative_halo,
                    no_storage_slot,
                                     {},
                };
                for (unsigned int i = 0; i < op_count; ++i) {
                    const auto&        stage        = stage_flow_infos[i];
                    const unsigned int input_domain = input_domain_at(stage_flow_infos, i);
                    if (input_domain != current_domain) {
                        current_domain          = input_domain;
                        domains[current_domain] = pipeline_domain_metadata {
                            stage.input_tile,
                            stage.cumulative_halo,
                            no_storage_slot,
                            {},
                        };
                    }
                    if (partial_ops[i].kind() == stage_kind::stencil_compute) {
                        // Engaged but not yet assigned: the next pass binds the required pong view index.
                        domains[current_domain].pong_slot = no_storage_slot;
                    }
                }
                const auto& last_stage = stage_flow_infos[op_count - 1];
                if (last_stage.output_domain != current_domain) {
                    domains[last_stage.output_domain] = pipeline_domain_metadata {
                        last_stage.output_tile,
                        Halo4::make_empty(),
                        no_storage_slot,
                        {},
                    };
                }
            }

            // Reserves typed view indices, not physical allocations. The arena planner reuses their backing memory.
            NPPDX_DECL_SC void assign_materialized_slots(
                const Array<pipeline_stage_flow_info, op_count>& stage_flow_infos, pipeline_storage_plan& plan) {
                plan.domains[0].ping_slot = 0;
                if (plan.domains[0].needs_pong()) {
                    plan.domains[0].pong_slot = 1;
                }

                int next_slot = static_cast<int>(plan.domains[0].slot_count());
                for (unsigned int i = 0; i < op_count; ++i) {
                    plan.stages[i] = pipeline_stage_slot_metadata {
                        no_storage_slot,
                        no_storage_slot,
                        stage_flow_infos[i].has_temp_storage ? next_slot : no_storage_slot,
                        stage_memory_strategy::invalid,
                    };

                    if (stage_flow_infos[i].has_temp_storage) {
                        ++next_slot;
                    }
                    if (stage_flow_infos[i].output_domain != input_domain_at(stage_flow_infos, i)) {
                        const unsigned int domain      = stage_flow_infos[i].output_domain;
                        plan.domains[domain].ping_slot = next_slot;
                        if (plan.domains[domain].needs_pong()) {
                            plan.domains[domain].pong_slot = next_slot + 1;
                        }
                        next_slot += static_cast<int>(plan.domains[domain].slot_count());
                    }
                }
            }

            // Wires each stage to its input/output slots. latest_slots tracks the most
            // recent slot written into each domain so subsequent same-domain stages can
            // pick up the correct input. The per-stage output_slot of the last stage
            // also serves as the "final slot" exgests read from.
            NPPDX_DECL_SC void assign_stage_slots(const Array<pipeline_stage_flow_info, op_count>& stage_flow_infos,
                                                  const Array<PartialExecOperator, op_count>&      partial_ops,
                                                  unsigned int domain_count, pipeline_storage_plan& plan) {
                int latest_slots[domain_capacity] = {};
                for (unsigned int domain = 0; domain < domain_count; ++domain) {
                    latest_slots[domain] = plan.domains[domain].ping_slot;
                }

                for (unsigned int i = 0; i < op_count; ++i) {
                    const unsigned int input_domain  = input_domain_at(stage_flow_infos, i);
                    const unsigned int output_domain = stage_flow_infos[i].output_domain;
                    int                input_slot    = no_storage_slot;
                    int                output_slot   = no_storage_slot;

                    if (partial_ops[i].kind() == stage_kind::ingest) {
                        output_slot = plan.domains[output_domain].ping_slot;
                    } else if (partial_ops[i].kind() == stage_kind::exgest_resize) {
                        input_slot = latest_slots[input_domain];
                    } else {
                        input_slot = latest_slots[input_domain];
                        if (stage_flow_infos[i].output_domain != input_domain_at(stage_flow_infos, i)) {
                            output_slot = plan.domains[output_domain].ping_slot;
                        } else if (partial_ops[i].kind() == stage_kind::pointwise_compute) {
                            output_slot = input_slot;
                        } else {
                            const int ping = plan.domains[input_domain].ping_slot;
                            const int pong = plan.domains[input_domain].pong_slot.value();
                            output_slot    = (input_slot == ping) ? pong : ping;
                        }
                    }

                    plan.stages[i].input_slot      = input_slot;
                    plan.stages[i].output_slot     = output_slot;
                    plan.stages[i].memory_strategy = classify_stage_memory_strategy(
                        partial_ops[i].kind(), input_slot, output_slot, plan.stages[i].temp_slot, no_storage_slot);

                    if (output_slot != no_storage_slot) {
                        latest_slots[output_domain] = output_slot;
                    }
                }
            }

        public:
            NPPDX_DECL_CI layout_props finalized_layout(unsigned int i) const {
                const unsigned int input_domain = input_domain_at(stage_flow_infos, i);
                const Halo4        domain_halo  = storage_plan.domains[input_domain].domain_memory_halo;

                // Finalized executions see the full domain halo; compute stages keep their cumulative halo
                // so operators can distinguish useful input extent from padding.
                return layout_props {
                    stage_flow_infos[i].input_tile,
                    domain_halo,
                    storage_plan.stages[i].memory_strategy != stage_memory_strategy::ingest
                        ? stage_flow_infos[i].cumulative_halo
                        : domain_halo,
                };
            }

            // Supply the same operations used to produce this analysis; their properties are not copied into flow.
            NPPDX_DECL_CI Array<pipeline_stage_info, op_count> stage_infos(
                const Array<PartialExecOperator, op_count>& partial_ops) const {
                Array<pipeline_stage_info, op_count> result = {};
                for (unsigned int i = 0; i < op_count; ++i) {
                    const pipeline_stage_flow_info&     stage = stage_flow_infos[i];
                    const pipeline_stage_slot_metadata& slots = storage_plan.stages[i];
                    result[i]                                 = pipeline_stage_info {
                        input_domain(i),           partial_ops[i].kind(), slots,
                        partial_ops[i].local_halo, stage.cumulative_halo, partial_ops[i].resize_info,
                    };
                }
                return result;
            }
        };

        template<int CoreOpCount>
        NPPDX_DECL_CI pipeline_value_analysis<CoreOpCount> analyze_pipeline(
            const PipelineOperator<CoreOpCount>& value) {
            // The caller supplies a validated linear core: optional ingest followed by compute stages.
            using result_t                                        = pipeline_value_analysis<CoreOpCount>;
            auto                                     stages       = result_t::make_stage_flow_infos(value);
            const unsigned int                       domain_count = stages[CoreOpCount - 1].output_domain + 1u;
            typename result_t::pipeline_storage_plan plan {};
            result_t::initialize_domain_metadata(stages, value.stages, plan.domains);
            // Probe temp presence with the layout the stage executes with (finalized_layout): a banded two-pass sizes
            // its band from the row pitch, which includes the domain's memory halo.
            for (unsigned int i = 0; i < CoreOpCount; ++i) {
                const Halo4 domain_halo    = plan.domains[result_t::input_domain_at(stages, i)].domain_memory_halo;
                stages[i].has_temp_storage = !value.stages[i]
                                                  .get_storage_config(layout_props {stages[i].input_tile, domain_halo,
                                                                                    stages[i].cumulative_halo})
                                                  .temp.empty();
            }
            result_t::assign_materialized_slots(stages, plan);
            result_t::assign_stage_slots(stages, value.stages, domain_count, plan);
            return {stages, plan};
        }

    } // namespace detail
} // namespace nppdx

#endif // NPPDX_DETAIL_PIPELINE_ANALYSIS_HPP
