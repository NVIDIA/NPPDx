/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_GEOMETRY_HPP
#define NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_GEOMETRY_HPP

#include "nppdx/detail/config.hpp"
#include "nppdx/detail/decl.hpp"
#include "nppdx/operators/halo.hpp"
#include "nppdx/types.hpp"
#include "nppdx/utils.hpp"

// Resize tile geometry. Horizontal and vertical are independent: each axis has its own phase and cell cluster.
//
// Phase. A J:K resize maps J source pixels to K output pixels; J and K are coprime (Resize and ExgestResize assert
// it). Where an output pixel's center lands between source pixels (its phase) repeats every K outputs, and the filter
// weights depend only on the phase. If a tile's first output is at phase 0, its weights are fixed at compile time.
//
// Cell cluster. The fewest output pixels along an axis that are whole exgest cells and whole phase periods:
// lcm(cell, K). A cluster starts at phase 0 and spans a whole number of source pixels, cluster * J/K. With
// the <4,2> cell, a 3:2 cluster is one cell, 4x2 outputs from 6x3 sources; a 1:3 cluster is 3x3 cells, 12x6
// outputs from 4x2 sources.
//
// Shingling. Input tiles need not be multiples of the resized output cells (cell clusters): any tile that is even on
// both axes gets full coverage. Shingling is a patterned overlap that ensures that coverage: each tile computes the
// clusters that start inside it, so its last cluster can overlap its neighbor's and both write the shared outputs.
// They agree because the phase is computed exactly from the integer output index. The source read past the tile is
// the cluster halo, added to the filter halo; at the image's right and bottom edges, ingest replicates and exgest
// clips.

namespace nppdx::detail::backend::resize {

    // Output pixels in one cell cluster.
    NPPDX_DECL_CIHD uint2 resize_cell_cluster(uint2 cell, uint output_samples) {
        return lcm(cell, uint2::uniform(output_samples));
    }

    // Source pixels one cell cluster spans.
    NPPDX_DECL_CIHD uint2 resize_cell_cluster_source(uint2 cell, uint input_samples, uint output_samples) {
        return resize_cell_cluster(cell, output_samples) * uint2::uniform(input_samples) /
               uint2::uniform(output_samples);
    }

    // Clusters each tile computes: the most cluster starts a tile of `stride` source pixels can hold.
    NPPDX_DECL_CIHD uint2 resize_cell_clusters_per_tile(uint2 stride, uint2 cluster_source) {
        return stride.ceil_div(cluster_source);
    }

    NPPDX_DECL_CIHD uint2 compute_resize_output_nominal_tile(uint2 input_nominal, uint2 cell, uint input_samples,
                                                             uint output_samples) {
        return resize_cell_clusters_per_tile(input_nominal,
                                             resize_cell_cluster_source(cell, input_samples, output_samples)) *
               resize_cell_cluster(cell, output_samples);
    }

    // True when every tile starts on a cluster, so tiles do not shingle.
    NPPDX_DECL_CIHD bool resize_tile_is_aligned(uint2 input_nominal, uint2 cell, uint input_samples,
                                                uint output_samples) {
        return (input_nominal % resize_cell_cluster_source(cell, input_samples, output_samples)).is_zero();
    }

    // Distance from a tile's source origin forward to its first cluster.
    NPPDX_DECL_CIHD int2 resize_cell_cluster_lead(int2 tile_origin, uint2 cell, uint input_samples,
                                                  uint output_samples) {
        return tile_origin.dir_rem<-1>(int2(resize_cell_cluster_source(cell, input_samples, output_samples)));
    }

    // The largest cell cluster lead of any tile: tile origins modulo a cluster's source are multiples of
    // gcd(tile, cluster source).
    NPPDX_DECL_CIHD int2 resize_max_cell_cluster_lead(uint2 input_nominal, uint2 cell, uint input_samples,
                                                      uint output_samples) {
        const uint2 source = resize_cell_cluster_source(cell, input_samples, output_samples);
        return int2(source - gcd(input_nominal, source));
    }

    // Output pixels that have source in an image of `input_size` pixels.
    NPPDX_DECL_CIHD uint2 resize_output_extent(uint2 input_size, uint input_samples, uint output_samples) {
        return (input_size * uint2::uniform(output_samples)).ceil_div(uint2::uniform(input_samples));
    }

    // First source index of output pixel `out`'s window. Even taps: floor(position) - (taps/2 - 1). One tap
    // (nearest) rounds half up.
    NPPDX_DECL_CIHD int resize_window_start(int out, uint input_samples, uint output_samples, int taps) {
        const int j = int(input_samples);
        const int k = int(output_samples);
        if (taps == 1) {
            return dir_quot<+1>((2 * out + 1) * j, 2 * k);
        }
        return dir_quot<+1>((2 * out + 1) * j - k, 2 * k) - (taps / 2 - 1);
    }

    // The source a tile's cell clusters read outside it: the windows of every output the tile computes, with its
    // clusters starting anywhere from 0 to the largest cell cluster lead into the tile.
    NPPDX_DECL_CIHD Halo4 resize_window_halo(uint2 input_nominal, uint2 cell, uint input_samples, uint output_samples,
                                             int taps) {
        const int2 n = int2(compute_resize_output_nominal_tile(input_nominal, cell, input_samples, output_samples));
        const int  first = resize_window_start(0, input_samples, output_samples, taps);
        const int2 last  = resize_max_cell_cluster_lead(input_nominal, cell, input_samples, output_samples) +
                          int2 {resize_window_start(n.x - 1, input_samples, output_samples, taps),
                                resize_window_start(n.y - 1, input_samples, output_samples, taps)} +
                          int2::uniform(taps) - int2(input_nominal);
        return Halo4 {int2::uniform(first < 0 ? -first : 0), int2 {last.x > 0 ? last.x : 0, last.y > 0 ? last.y : 0}};
    }

} // namespace nppdx::detail::backend::resize

#endif // NPPDX_DETAIL_BACKEND_RESIZE_RESIZE_GEOMETRY_HPP
