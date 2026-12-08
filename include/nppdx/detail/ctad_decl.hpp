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

#ifndef NPPDX_DETAIL_CTAD_DECL_HPP
#define NPPDX_DETAIL_CTAD_DECL_HPP

// Workarounds for older versions of Clang that treat execution-space qualifiers of deduction guides for aggregate
// constructors as the qualifiers of the constructor itself.

#if defined(__clang__) && defined(__CUDA__) && __clang_major__ <= 21
#define NPPDX_CTAD_DECL_HD __host__ __device__
#else
#define NPPDX_CTAD_DECL_HD
#endif

#endif // NPPDX_DETAIL_CTAD_DECL_HPP
