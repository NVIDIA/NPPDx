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

#ifndef NPPDX_PIPELINE_HPP
#define NPPDX_PIPELINE_HPP

#include "commondx/type_list.hpp"
#include "commondx/traits/dx_traits.hpp"

#include "nppdx/traits/nppdx_traits.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/detail/ctad_decl.hpp"
#include "nppdx/detail/apply.hpp"
#include "nppdx/detail/nppdx_description_arithmetic.hpp"
#include "nppdx/detail/pipeline/value_types.hpp"
#include "nppdx/utils.hpp"

#include "nppdx/detail/pipeline/composer_impl.hpp"

namespace nppdx {
    // Compose a pipeline from common arguments and a list of partial operations. The common arguments
    // are an operator expression such as decltype(SM<Arch>() + TileSize<X, Y>() + BlockDim<256, 1, 1>()).
    // SM and TileSize are required; optional BlockDim is applied to every stage. Partial operations are
    // finalized with the derived tile size, halo, and block dimensions.
    // value exposes the composed metadata with derived tiles, halos, storage slots, and launch geometry.
    // Current composed pipelines require all pipeline-managed shared-memory storages to use the same
    // value_type, alignment, and channel count; mixed storage representations are not supported.
    template<class PipelineArgsT, class... PartialOps>
    using pipeline_composer = detail::pipeline::composer_impl<PipelineArgsT, PartialOps...>;

    // These aliases include the complete execution layout and use the pipeline's storage views directly.
    template<class Pipeline, unsigned int I>
    using pipeline_description_t = typename Pipeline::template description<I>;

    template<class Pipeline, unsigned int I>
    using pipeline_execution_t = typename Pipeline::template execution<I>;

    template<class Pipeline, unsigned int Domain>
    using pipeline_domain_storage_t = typename Pipeline::template domain_storage<Domain>;

    template<class Pipeline, unsigned int I>
    using pipeline_stage_temp_storage_t = typename Pipeline::template stage_temp_storage<I>;

    namespace detail {
        template<class Pipeline>
        using pipeline_value_t = typename Pipeline::template domain_storage<0>::ChannelSliceType::value_type;
    } // namespace detail

    // The pipeline's shared memory as one array of its value type. Stage views are slices of it, so
    // objects in shared memory are constructed once, by make_pipeline_arena, and outlive every stage.
    template<class Pipeline>
    using PipelineArena =
        shared_memory::ChannelSlice<detail::pipeline_value_t<Pipeline>,
                                    Pipeline::shared_memory_size / sizeof(detail::pipeline_value_t<Pipeline>), 1>;

    template<class Pipeline>
    NPPDX_DECL_FD PipelineArena<Pipeline> make_pipeline_arena(unsigned char* smem) {
        static_assert(Pipeline::shared_memory_size % sizeof(detail::pipeline_value_t<Pipeline>) == 0,
                      "Pipeline shared memory must hold a whole number of values");
        return PipelineArena<Pipeline>::from_memory(smem);
    }

    namespace detail {
        template<class Storage, class Pipeline, uint Offset>
        NPPDX_DECL_FD Storage pipeline_storage_at(const PipelineArena<Pipeline>& arena) {
            using value_t = pipeline_value_t<Pipeline>;
            static_assert(NPPDX_STD::is_same_v<typename Storage::ChannelSliceType::value_type, value_t>,
                          "Pipeline storages must use the pipeline's value type");
            static_assert(Offset % Storage::ChannelSliceType::alignment == 0,
                          "Pipeline storage offsets must keep the storage alignment");
            // The arena starts at the aligned shared-memory base, so the offset alone keeps the view aligned.
            return shared_memory::detail::slice_aligned_tile_storage<Storage>(arena.ptr() + Offset / sizeof(value_t));
        }
    } // namespace detail

    // Typed views of stage I's buffers in the pipeline's arena, for calling execute manually.
    // The arena is reused: a view is valid only until a later stage overwrites its range. In-place stages get
    // the same memory from input and output. Use manual slice_into_tile_storage allocations when a branch must
    // preserve an earlier stage's data.
    template<uint I, class Pipeline>
    NPPDX_DECL_FD auto pipeline_input_storage(const PipelineArena<Pipeline>& arena) {
        static_assert(I < Pipeline::op_count, "pipeline_input_storage index out of range");
        static_assert(Pipeline::stage_infos[I].kind != detail::stage_kind::ingest,
                      "Ingest stages have no input storage");
        using storage_t = typename Pipeline::template domain_storage<Pipeline::stage_infos[I].input_domain>;
        return detail::pipeline_storage_at<storage_t, Pipeline, Pipeline::value.input_storage_offset(I)>(arena);
    }

    template<uint I, class Pipeline>
    NPPDX_DECL_FD auto pipeline_output_storage(const PipelineArena<Pipeline>& arena) {
        static_assert(I < Pipeline::op_count, "pipeline_output_storage index out of range");
        static_assert(Pipeline::stage_infos[I].kind != detail::stage_kind::exgest,
                      "Exgest stages have no output storage");
        using storage_t = typename Pipeline::template domain_storage<Pipeline::stage_infos[I].output_domain()>;
        return detail::pipeline_storage_at<storage_t, Pipeline, Pipeline::value.output_storage_offset(I)>(arena);
    }

    template<uint I, class Pipeline>
    NPPDX_DECL_FD auto pipeline_temp_storage(const PipelineArena<Pipeline>& arena) {
        static_assert(I < Pipeline::op_count, "pipeline_temp_storage index out of range");
        static_assert(Pipeline::stage_infos[I].slot_metadata.temp_storage_bytes > 0, "This stage has no temp storage");
        using storage_t = typename Pipeline::template stage_temp_storage<I>;
        return detail::pipeline_storage_at<storage_t, Pipeline, Pipeline::value.temp_storage_offset(I)>(arena);
    }

    template<unsigned int I, class Pipeline, class... Args>
    NPPDX_DECL_FD void execute_pipeline_stage(const PipelineArena<Pipeline>& arena, Args&&... args) {
        static_assert(I < Pipeline::op_count, "execute_pipeline_stage index out of range");

        using stage_exec_t = typename Pipeline::template execution<I>;
        constexpr detail::stage_memory_strategy memory_strategy =
            Pipeline::stage_infos[I].slot_metadata.memory_strategy;

        static_assert(memory_strategy != detail::stage_memory_strategy::invalid,
                      "Unsupported pipeline stage memory strategy in execute_pipeline_stage");
        static_assert(
            Pipeline::stage_infos[I].kind != detail::stage_kind::resize_compute ||
                Pipeline::value.domains[Pipeline::stage_infos[I].output_domain()].memory_halo == Halo4::make_empty(),
            "A stage that needs a halo (stencil or resize) after a resize is not supported yet: resize "
            "does not write its output halo");

        // Stage execute overloads synchronize before returning; no additional inter-stage barrier is needed.
        // Dispatch through the memory strategy computed by pipeline analysis.
        if constexpr (memory_strategy == detail::stage_memory_strategy::ingest) {
            static_assert(sizeof...(Args) > 0,
                          "Ingest pipeline stages require external input arguments in execute_pipeline_stage");

            auto ingest = [&](auto&& input, auto&&... tail) {
                stage_exec_t().execute(NPPDX_STD::forward<decltype(input)>(input),
                                       pipeline_output_storage<I, Pipeline>(arena),
                                       NPPDX_STD::forward<decltype(tail)>(tail)...);
            };
            ingest(NPPDX_STD::forward<Args>(args)...);
        } else if constexpr (memory_strategy == detail::stage_memory_strategy::exgest ||
                             memory_strategy == detail::stage_memory_strategy::in_place_compute) {
            static_assert(memory_strategy != detail::stage_memory_strategy::exgest || sizeof...(Args) > 0,
                          "Exgest pipeline stages require external output arguments in execute_pipeline_stage");

            stage_exec_t().execute(pipeline_input_storage<I, Pipeline>(arena), NPPDX_STD::forward<Args>(args)...);
        } else if constexpr (memory_strategy == detail::stage_memory_strategy::exgest_resize) {
            // An ExgestResize reads the tile at its position and leaves it for the stages after it.
            static_assert(sizeof...(Args) > 0,
                          "ExgestResize pipeline stages require external output arguments in execute_pipeline_stage");

            if constexpr (Pipeline::stage_infos[I].slot_metadata.temp_storage_bytes > 0) {
                stage_exec_t().execute(pipeline_input_storage<I, Pipeline>(arena),
                                       pipeline_temp_storage<I, Pipeline>(arena), NPPDX_STD::forward<Args>(args)...);
            } else {
                stage_exec_t().execute(pipeline_input_storage<I, Pipeline>(arena), NPPDX_STD::forward<Args>(args)...);
            }
        } else if constexpr (memory_strategy == detail::stage_memory_strategy::temp_buffered_compute) {
            stage_exec_t().execute(pipeline_input_storage<I, Pipeline>(arena),
                                   pipeline_temp_storage<I, Pipeline>(arena),
                                   pipeline_output_storage<I, Pipeline>(arena), NPPDX_STD::forward<Args>(args)...);
        } else {
            static_assert(memory_strategy == detail::stage_memory_strategy::ping_pong_compute,
                          "Unhandled pipeline stage memory strategy in execute_pipeline_stage");
            stage_exec_t().execute(pipeline_input_storage<I, Pipeline>(arena),
                                   pipeline_output_storage<I, Pipeline>(arena), NPPDX_STD::forward<Args>(args)...);
        }
    }

    // One output image of a pipeline: a pointer or an ImageLayout, the size the user allocated, and optionally the
    // alpha its exgest writes to an alpha channel, in the output format's sample range (see nppdx::alpha_max).
    // Without an alpha, the exgest writes its format's opaque value.
    // The constructor, not a deduction guide, deduces T: clang treats a user-declared guide as a host function, so
    // `pipeline_output {data, size}` in a kernel would not compile.
    template<class T>
    struct pipeline_output {
        NPPDX_DECL_CHD pipeline_output(T data_, int2 size_): data(data_), size(size_) {}
        NPPDX_DECL_CHD pipeline_output(T data_, int2 size_, float alpha_): data(data_), size(size_), alpha(alpha_) {}

        T                      data;
        int2                   size;
        simple_optional<float> alpha;
    };

    // The source image of a pipeline: a pointer, an ImageLayout or texture handles, and the source's size. When the
    // ingest has a CoordMap it also takes the map's parameters: for a crop, the region of the source to read.
    template<class T, class MapParams = void>
    struct pipeline_input {
        // The size of the part of the source the ingest reads.
        NPPDX_DECL_CHD int2 selected_size() const { return int2(map_params.size); }

        T         data;
        int2      source_size;
        MapParams map_params;
    };

    // An ingest without a CoordMap reads the whole source.
    template<class T>
    struct pipeline_input<T, void> {
        NPPDX_DECL_CHD int2 selected_size() const { return source_size; }

        T    data;
        int2 source_size;
    };

    template<class T>
    NPPDX_CTAD_DECL_HD pipeline_input(T, int2) -> pipeline_input<T>;

    template<class T, class MapParams>
    NPPDX_CTAD_DECL_HD pipeline_input(T, int2, MapParams) -> pipeline_input<T, MapParams>;

    namespace detail {
        namespace pipeline_execute_detail {
            // The position of stage I among the stages that write an image.
            template<class Pipeline>
            NPPDX_DECL_CI unsigned int output_ordinal(unsigned int i) {
                unsigned int n = 0;
                for (unsigned int j = 0; j < i; ++j) {
                    n += Pipeline::stage_infos[j].kind == stage_kind::exgest_resize ||
                         Pipeline::stage_infos[j].kind == stage_kind::exgest;
                }
                return n;
            }

            template<unsigned int I, class Pipeline, class T, class MapParams, class OutputTuple>
            NPPDX_DECL_FD void execute_pipeline_stage_outputs(const PipelineArena<Pipeline>&      arena,
                                                              const pipeline_input<T, MapParams>& input,
                                                              OutputTuple&                        outputs) {
                constexpr stage_kind kind = Pipeline::stage_infos[I].kind;

                if constexpr (kind == stage_kind::ingest) {
                    constexpr bool has_map_params = !NPPDX_STD::is_void_v<MapParams>;
                    constexpr bool has_coord_map = ingest_data_of_v<typename Pipeline::template description<I>>.has_coord_map();
                    static_assert(has_coord_map == has_map_params,
                        "A pipeline_input carries map parameters exactly when the ingest has a CoordMap");
                    if constexpr (has_map_params) {
                        execute_pipeline_stage<I, Pipeline>(arena, input.data, input.source_size.x, input.source_size.y,
                                                            input.map_params);
                    } else {
                        execute_pipeline_stage<I, Pipeline>(arena, input.data, input.source_size.x,
                                                            input.source_size.y);
                    }
                } else if constexpr (kind == stage_kind::exgest_resize || kind == stage_kind::exgest) {
                    // One call either way: the stage is inlined, so a branch per alpha source would emit it twice.
                    using stage_t      = typename Pipeline::template execution<I>;
                    auto&       output = NPPDX_STD::get<output_ordinal<Pipeline>(I)>(outputs);
                    const float alpha  = output.alpha.has_value() ? output.alpha.value()
                                                                  : default_alpha(packing_format_of_v<stage_t>);
                    if constexpr (kind == stage_kind::exgest_resize) {
                        // An ExgestResize reads the virtual image, in ingest coordinates. No compute-stage Resize
                        // precedes it (see ExgestResizeData), so that is the size of the image it reads.
                        const int2 image = input.selected_size();
                        execute_pipeline_stage<I, Pipeline>(arena, output.data, image.x, image.y, output.size.x,
                                                            output.size.y, alpha);
                    } else {
                        execute_pipeline_stage<I, Pipeline>(arena, output.data, output.size.x, output.size.y, alpha);
                    }
                } else {
                    execute_pipeline_stage<I, Pipeline>(arena, 0, 0);
                }
            }
        } // namespace pipeline_execute_detail
    } // namespace detail

    // Runs a pipeline that writes several images: one pipeline_output per exgest and ExgestResize, in stage order.
    // The stages after the ingest see an image of input.selected_size(), which is also the size the launch
    // grid covers (Pipeline::calculate_launch_grid_dim(input, output_size)). ExgestResize is how such a pipeline
    // resizes; a compute-stage Resize does not combine with it.
    template<class Pipeline, class T, class MapParams, class... Outputs>
    NPPDX_DECL_FD void execute_pipeline(const PipelineArena<Pipeline>& arena, const pipeline_input<T, MapParams>& input,
                                        pipeline_output<Outputs>... outputs) {
        static_assert(Pipeline::has_ingest,
                      "execute_pipeline currently requires pipelines with a leading ingest stage");
        static_assert(Pipeline::ingest_count == 1, "execute_pipeline currently supports exactly one ingest stage");
        static_assert(sizeof...(Outputs) == Pipeline::exgest_resize_count + Pipeline::exgest_count,
                      "execute_pipeline takes one pipeline_output per exgest and ExgestResize, in stage order");
        static_assert(Pipeline::domain_count <= 2,
                      "execute_pipeline currently supports only pipelines that preserve tile domain or introduce a "
                      "single output domain; pass explicit per-domain extents for more complex resize chains");

        NPPDX_STD::tuple<pipeline_output<Outputs>...> output_tuple {outputs...};
        detail::do_apply_until<static_cast<int>(Pipeline::op_count)>([&](auto... index_tags) {
            // The comma fold executes stages in pipeline order.
            (detail::pipeline_execute_detail::execute_pipeline_stage_outputs<
                 detail::index_from_tag<decltype(index_tags)>::value, Pipeline>(arena, input, output_tuple),
             ...);
        });
    }

    // As above, for an ingest without a CoordMap: the source and its size.
    template<class Pipeline, class InputArg, class... Outputs>
    NPPDX_DECL_FD void execute_pipeline(const PipelineArena<Pipeline>& arena, InputArg&& input, int2 input_size,
                                        pipeline_output<Outputs>... outputs) {
        execute_pipeline<Pipeline>(arena, pipeline_input<NPPDX_STD::decay_t<InputArg>> {input, input_size}, outputs...);
    }

    // Runs a pipeline that writes one image.
    template<class Pipeline, class InputArg, class OutputArg>
    NPPDX_DECL_FD void execute_pipeline(const PipelineArena<Pipeline>& arena, InputArg&& input, OutputArg&& output,
                                        int2 input_size, int2 output_size) {
        execute_pipeline<Pipeline>(arena, NPPDX_STD::forward<InputArg>(input), input_size,
                                   pipeline_output<NPPDX_STD::decay_t<OutputArg>> {output, output_size});
    }

    // Runs a pipeline that writes one image, with the alpha its exgest writes to an alpha channel.
    template<class Pipeline, class InputArg, class OutputArg>
    NPPDX_DECL_FD void execute_pipeline(const PipelineArena<Pipeline>& arena, InputArg&& input, OutputArg&& output,
                                        int2 input_size, int2 output_size, float alpha) {
        execute_pipeline<Pipeline>(arena, NPPDX_STD::forward<InputArg>(input), input_size,
                                   pipeline_output<NPPDX_STD::decay_t<OutputArg>> {output, output_size, alpha});
    }
} // namespace nppdx

#endif // NPPDX_PIPELINE_HPP
