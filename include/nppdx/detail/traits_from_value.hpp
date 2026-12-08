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

#ifndef NPPDX_DETAIL_TRAITS_FROM_VALUE_HPP
#define NPPDX_DETAIL_TRAITS_FROM_VALUE_HPP

#include <nppdx/detail/config.hpp>
#include <nppdx/detail/decl.hpp>
#include <nppdx/detail/apply.hpp>
#include <nppdx/utils.hpp>
#include <nppdx/types.hpp>

#include <commondx/type_list.hpp>

#include NPPDX_STD_INCLUDE_CSTDDEF
#include NPPDX_STD_INCLUDE_TYPE_TRAITS
#include NPPDX_STD_INCLUDE_UTILITY

// These utilities convert structured constexpr values into traits types whose template arguments encode
// the original scalar values. NPPDX_TRAITS_FROM_VALUE expands a value into scalar carriers (CVal types),
// then reconstructs a nested traits type. In the other direction, traits_impl_base reconstructs a structured
// value from scalar carriers and child traits that expose their values.
//
// The same value type and scalar values can represent several different traits families, so the desired
// family must be selected explicitly. A traits target wraps a traits type template in an ordinary type that
// can be passed through the conversion machinery. It specifies the associated value_type, the traits_type
// template (or a builder for mixed type/non-type parameters), and the child_targets for its logical children.
//
// Child targets follow the order of the value's accessors. A scalar child uses scalar_traits_from_value_target
// and becomes a CVal carrying that scalar. A structured child has its own traits target, which recursively
// selects the traits family for that child. For example, an Outer structure containing an Inner structure and a
// bool needs child targets <InnerTarget, scalar_traits_from_value_target>: the first rebuilds InnerTraits from
// Inner's scalars, while the second carries the bool. Outer's traits template then receives that nested traits type and
// the bool carrier. Choosing a different target for Inner can produce a different nested traits type from
// exactly the same value, without changing Outer's value representation.

namespace nppdx::detail {

    template<class T>
    struct type_tag {
        using type = T;
    };

    template<int Index, typename TypeListT>
    using type_list_element_t = typename commondx::type_list_element<Index, TypeListT>::type;

    template<auto... Vs>
    using val_list = commondx::type_list<CVal<Vs>...>;

    // Value types may provide a nested Accessors list. Specializations also allow the conversion to inspect
    // established NPPDx value types without coupling those types to this experimental facility.
    template<class T, class = void>
    struct value_accessors {
    };

    template<class T>
    struct value_accessors<T, NPPDX_STD::void_t<typename T::Accessors>> {
        using type = typename T::Accessors;
    };

    template<class T>
    struct value_accessors<vec2<T>> {
        using type = val_list<&vec2<T>::x, &vec2<T>::y>;
    };

    template<template<typename...> class Container, typename... Ts>
    CVal<sizeof...(Ts)> sizeof_helper(Container<Ts...>);

    template<typename T>
    NPPDX_DECL_SC NPPDX_STD::size_t list_size = decltype(sizeof_helper(NPPDX_STD::declval<T>()))::value;

    template<template<typename> class Function, template<typename...> class Container, typename... T>
    Container<Function<T>...> map_helper(Container<T...>);

    template<template<typename> class Function, typename TypeContainer>
    using Map = decltype(map_helper<Function>(NPPDX_STD::declval<TypeContainer>()));

    template<template<class> class... Templs>
    struct Composition;

    template<template<class> class Templ1, template<class> class... TemplRest>
    struct Composition<Templ1, TemplRest...> {
        template<typename T>
        using tpl = Templ1<typename Composition<TemplRest...>::template tpl<T>>;
    };

    template<>
    struct Composition<> {
        template<typename T>
        using tpl = T;
    };

    template<typename T>
    NPPDX_DECL_SC bool dependent_false_from_t = false;

    template<typename T, typename U>
    T target_type_helper(T U::*);

    template<typename T>
    using target_type = decltype(target_type_helper(NPPDX_STD::declval<T>()));

    // A traits target packages the value type, requested traits family, and one child target per value accessor.
    // The explicit family selection allows the same value type to be reconstructed as different traits types.
    template<class ValueT, template<class...> class TraitsT, class ChildTargetsT>
    struct traits_from_value_target {
        using value_type    = ValueT;
        using child_targets = ChildTargetsT;

        template<class... Ts>
        using traits_type = TraitsT<Ts...>;
    };

    // Some traits templates mix type and non-type parameters. Their builder accepts the decomposed CVal types and
    // exposes the reconstructed traits type through a nested type alias.
    template<class ValueT, template<class...> class TraitsBuilderT, class ChildTargetsT>
    struct traits_from_value_builder_target {
        using value_type    = ValueT;
        using child_targets = ChildTargetsT;

        template<class... Ts>
        using traits_type = typename TraitsBuilderT<Ts...>::type;
    };

    struct scalar_traits_from_value_target {
    };

    template<typename T, typename TargetT, typename = void>
    struct recompose_helper {
        static_assert(dependent_false_from_t<T>, "Value cannot be converted to the requested traits target.");
    };

    template<int I, typename SubTypes, typename ChildTargets>
    struct scalar_count {
        NPPDX_DECL_SC int value =
            recompose_helper<type_list_element_t<I, SubTypes>, type_list_element_t<I, ChildTargets>>::TotalScalarCount;
    };

    template<int I, typename SubTypes, typename ChildTargets>
    struct lower_scalar_count {
        NPPDX_DECL_SC int value = lower_scalar_count<I - 1, SubTypes, ChildTargets>::value +
                                  scalar_count<I - 1, SubTypes, ChildTargets>::value;
    };

    template<typename SubTypes, typename ChildTargets>
    struct lower_scalar_count<0, SubTypes, ChildTargets> {
        NPPDX_DECL_SC int value = 0;
    };

    template<int ElementIndex, int SubIndex>
    struct scalar_index {
        NPPDX_DECL_SC int element_index = ElementIndex;
        NPPDX_DECL_SC int sub_index     = SubIndex;
    };

    template<int I, int ElementIndex, typename SubTypes, typename ChildTargets,
             bool IsCurrent = (I < scalar_count<ElementIndex, SubTypes, ChildTargets>::value)>
    struct scalar_index_helper;

    template<int I, int ElementIndex, typename SubTypes, typename ChildTargets>
    struct scalar_index_helper<I, ElementIndex, SubTypes, ChildTargets, true> {
        using type = scalar_index<ElementIndex, I>;
    };

    template<int I, int ElementIndex, typename SubTypes, typename ChildTargets>
    struct scalar_index_helper<I, ElementIndex, SubTypes, ChildTargets, false> {
        using type = typename scalar_index_helper<I - scalar_count<ElementIndex, SubTypes, ChildTargets>::value,
                                                  ElementIndex + 1, SubTypes, ChildTargets>::type;
    };

    template<int I, typename SubTypes, typename ChildTargets>
    using scalar_index_t = typename scalar_index_helper<I, 0, SubTypes, ChildTargets>::type;

    template<typename T, typename TargetT>
    struct recompose_helper<T, TargetT,
                            NPPDX_STD::enable_if_t<NPPDX_STD::is_scalar_v<T> &&
                                                   NPPDX_STD::is_same_v<TargetT, scalar_traits_from_value_target>>> {
        NPPDX_DECL_SC int TotalScalarCount = 1;

        template<int I>
        NPPDX_DECL_NSCFHD T extract(T val) {
            return val;
        }

        template<int BaseOff, typename ScalarCVals>
        NPPDX_DECL_NSCFHD auto compose() {
            return type_tag<type_list_element_t<BaseOff, ScalarCVals>> {};
        }
    };

    template<typename T, typename TargetT>
    struct recompose_helper<T, TargetT,
                            NPPDX_STD::void_t<typename value_accessors<T>::type, typename TargetT::value_type,
                                              typename TargetT::child_targets>> {
        static_assert(NPPDX_STD::is_same_v<T, typename TargetT::value_type>,
                      "Traits target does not match the value type.");

        using Accessors                                 = typename value_accessors<T>::type;
        using ChildTargets                              = typename TargetT::child_targets;
        using SubTypes                                  = Map<Composition<target_type, carried_type>::tpl, Accessors>;
        NPPDX_DECL_SC NPPDX_STD::size_t SubElementCount = list_size<SubTypes>;
        static_assert(SubElementCount == list_size<ChildTargets>,
                      "Traits target must specify one child target per value accessor.");
        NPPDX_DECL_SC int TotalScalarCount =
            lower_scalar_count<static_cast<int>(SubElementCount), SubTypes, ChildTargets>::value;

        template<int I>
        // GCC 9 rejects member reads through a reference when they form non-type template arguments.
        NPPDX_DECL_NSCHD auto extract(const T val) {
            using idx          = scalar_index_t<I, SubTypes, ChildTargets>;
            using accessor     = type_list_element_t<idx::element_index, Accessors>;
            using ttype        = target_type<carried_type<accessor>>;
            using child_target = type_list_element_t<idx::element_index, ChildTargets>;
            return recompose_helper<ttype, child_target>::template extract<idx::sub_index>(val.*accessor::value);
        }

        template<int BaseOff, typename ScalarCVals>
        NPPDX_DECL_NSCFHD auto compose() {
            return do_apply_until<static_cast<int>(SubElementCount)>([](auto... a) {
                return type_tag<typename TargetT::template traits_type<
                    typename decltype(recompose_helper<
                                      type_list_element_t<index_from_tag<NPPDX_STD::decay_t<decltype(a)>>::value,
                                                          SubTypes>,
                                      type_list_element_t<index_from_tag<NPPDX_STD::decay_t<decltype(a)>>::value,
                                                          ChildTargets>>::
                                          template compose<
                                              BaseOff + lower_scalar_count<
                                                            index_from_tag<NPPDX_STD::decay_t<decltype(a)>>::value,
                                                            SubTypes, ChildTargets>::value,
                                              ScalarCVals>())::type...>> {};
            });
        }
    };

#define NPPDX_TRAITS_FROM_VALUE(TraitsT, TargetT, Val)                                                                \
   \
    NPPDX_DECL_SC auto tmp_throwaway_##TraitsT##_value    = Val;                                                      \
    NPPDX_DECL_SC auto tmp_throwaway_##TraitsT##_type_tag = []() {                                                    \
        namespace ns = ::nppdx::detail;                                                                               \
        using H      = ns::recompose_helper<NPPDX_STD::decay_t<decltype(tmp_throwaway_##TraitsT##_value)>, TargetT>;  \
        return ns::do_apply_until<H::TotalScalarCount>([](auto... args) {                                             \
            return H::compose<0,                                                                                      \
                              ns::val_list<H::extract<ns::index_from_tag<NPPDX_STD::decay_t<decltype(args)>>::value>( \
                                  tmp_throwaway_##TraitsT##_value)...>>();                                            \
        });                                                                                                           \
    }();                                                                                                              \
    (void)tmp_throwaway_##TraitsT##_type_tag;                                                                         \
    using TraitsT = typename decltype(tmp_throwaway_##TraitsT##_type_tag)::type

    // Inspect the member type without probing a call on data values such as nullptr.
    // Keep function-pointer data as a value; only actual static member functions are accessors.
    template<typename T>
    struct get_val_helper {
        NPPDX_DECL_NSCFHD auto value() {
            if constexpr (NPPDX_STD::is_function_v<decltype(T::value)>) {
                return T::value();
            } else {
                return T::value;
            }
        }
    };

    template<typename T>
    NPPDX_DECL_CI auto get_val = get_val_helper<T>::value();

    template<typename ValT, typename... ArgsT>
    struct traits_impl_base {
        // MSVC can reject decltype(T::value) in get_val_helper when this accessor has a deduced auto return
        // type (C3539). Its result type is already known, so expose it explicitly before inspecting the member.
        NPPDX_DECL_SC ValT value() { return ValT {get_val<ArgsT>...}; }
    };

} // namespace nppdx::detail

#endif // NPPDX_DETAIL_TRAITS_FROM_VALUE_HPP
