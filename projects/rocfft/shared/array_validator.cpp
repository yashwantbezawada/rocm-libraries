// Copyright (C) 2022 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "arithmetic.h"
#include "array_validator.h"

namespace
{
    struct array_validator_exception : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    struct array_axis
    {
        array_axis(size_t length, size_t stride)
            : l(length)
            , s(stride)
        {
        }

        const size_t& length() const
        {
            return l;
        }
        const size_t& stride() const
        {
            return s;
        }

        bool operator==(const array_axis& other) const
        {
            return l == other.l && s == other.s;
        }

        bool operator<(const array_axis& other) const
        {
            return s < other.s || (s == other.s && l < other.l);
        }

        size_t idx_last_entry() const
        {
            return s * (l - 1);
        }

    private:
        size_t l;
        size_t s;
    };

    struct nontrivial_array_t
    {

    public:
        nontrivial_array_t(const std::vector<array_axis>& axes)
        {
            dimensions.clear();
            for(size_t dim = 0; dim < axes.size(); dim++)
            {
                if(axes[dim].length() == 0) // trivial degenerate case
                {
                    std::stringstream info;
                    info << "Zero length detected along dimension " << dim;
                    throw array_validator_exception(info.str());
                }
                if(axes[dim].length() == 1)
                    continue; // trivial lengths are ignored from considerations

                if(axes[dim].stride() == 0) // trivial degenerate case
                {
                    std::stringstream info;
                    info << "Zero stride for non-unit length detected along dimension " << dim;
                    throw array_validator_exception(info.str());
                }
                dimensions.emplace_back(axes[dim]);
            }
            std::sort(dimensions.begin(), dimensions.end());
            // dimensions contains only the non-trivial array axes (lengths > 1 and non-zero strides),
            // sorted by increasing stride values
        }

        nontrivial_array_t(const std::vector<size_t>& lengths, const std::vector<size_t>& strides)
        {
            if(lengths.size() != strides.size())
                throw array_validator_exception("Inconsistent sizes between lengths and strides");
            std::vector<array_axis> axes;
            for(size_t dim = 0; dim < lengths.size(); dim++)
                axes.emplace_back(lengths[dim], strides[dim]);
            nontrivial_array_t tmp(axes);
            *this = std::move(tmp);
        }

        // for sorting sub-arrays
        bool operator<(const nontrivial_array_t& b) const
        {
            if(size() != b.size())
                return size() < b.size();
            return dimensions < b.dimensions;
        }
        bool is_self_aliasing() const
        {
            return has_conflicts</*check_conflicts_for_subarrays = */ true>();
        }

        inline size_t size() const
        {
            return dimensions.size();
        }

    private:
        std::vector<array_axis> dimensions;

        // generates all possible ways to split the current arrays' axes in two sub-arrays of minimum size 1
        std::set<std::pair<nontrivial_array_t, nontrivial_array_t>> get_all_splits() const
        {
            std::set<std::pair<nontrivial_array_t, nontrivial_array_t>> ret;
            if(size() <= 1)
                return ret;
            for(size_t small_array_sz = 1; small_array_sz <= size() / 2; small_array_sz++)
            {
                std::vector<size_t> mask(size(), 0);
                std::fill(mask.begin() + size() - small_array_sz, mask.end(), 1);
                do
                {
                    std::vector<array_axis> large_array_axes = dimensions;
                    std::vector<array_axis> small_array_axes;
                    std::vector<int>        current_subset;
                    auto                    it = large_array_axes.begin();
                    for(size_t idx = 0; idx < size(); ++idx)
                    {
                        if(mask[idx] == 0)
                        {
                            it++;
                            continue;
                        }
                        small_array_axes.emplace_back(dimensions[idx]);
                        large_array_axes.erase(it);
                    }
                    if(large_array_axes < small_array_axes)
                    {
                        // if size() is even, this is required to avoid duplications
                        std::swap(small_array_axes, large_array_axes);
                    }
                    std::pair<nontrivial_array_t, nontrivial_array_t> to_add(small_array_axes,
                                                                             large_array_axes);
                    ret.insert(to_add);
                } while(std::next_permutation(mask.begin(), mask.end()));
            }
            return ret;
        }
        // computes the least common multiple of all strides
        size_t strides_lcm() const
        {
            if(size() < 1)
                throw std::runtime_error(
                    "nontrivial_array_t::strides_lcm() cannot be invoked by empty arrays");

            return std::accumulate(
                dimensions.begin() + 1,
                dimensions.end(),
                dimensions[0].stride(),
                [](size_t ret, const array_axis& axis) { return std::lcm(ret, axis.stride()); });
        }
        // computes the greatest common divisor of all strides
        size_t strides_gcd() const
        {
            if(size() < 1)
                throw std::runtime_error(
                    "nontrivial_array_t::strides_gcd() cannot be invoked by empty arrays");

            return std::accumulate(
                dimensions.begin() + 1,
                dimensions.end(),
                dimensions[0].stride(),
                [](size_t ret, const array_axis& axis) { return std::gcd(ret, axis.stride()); });
        }

        size_t nondegenerate_min_idx() const
        {
            return std::accumulate(
                dimensions.begin(), dimensions.end(), 0ULL, [](size_t acc, const array_axis& axis) {
                    return acc + axis.stride();
                });
        }

        size_t nondegenerate_max_idx() const
        {
            return std::accumulate(
                dimensions.begin(), dimensions.end(), 0ULL, [](size_t acc, const array_axis& axis) {
                    return acc + axis.idx_last_entry();
                });
        }

        template <bool check_conflicts_for_subarrays>
        bool has_conflicts() const
        {
            if(dimensions.size() < 2)
            {
                // nontrivial lengths associated with a zero stride are excluded by construction
                // --> no conflicts
                return false;
            }
            if(dimensions.size() == 2)
            {
                const auto c = strides_lcm();
                return std::all_of(
                    dimensions.begin(), dimensions.end(), [=](const array_axis& axis) {
                        return axis.idx_last_entry() >= c;
                    });
            }
            // find all ways to split current array in two sub-arrays
            const std::set<std::pair<nontrivial_array_t, nontrivial_array_t>> all_splits
                = get_all_splits();
            if constexpr(check_conflicts_for_subarrays)
            {
                // check for degenerate conflicts first, i.e., conflicts that do not require a
                // non-zero index value along some axis
                // (cheaper, lower-dimensional checks)
                if(std::any_of(all_splits.begin(),
                               all_splits.end(),
                               [](const std::pair<nontrivial_array_t, nontrivial_array_t>& split) {
                                   // no need to check for self-aliasing of subarrays of subarrays
                                   constexpr bool check_splits_in_children = false;
                                   return split.first.has_conflicts<check_splits_in_children>()
                                          || split.second.has_conflicts<check_splits_in_children>();
                               }))
                {
                    return true;
                }
            }
            // check conflicts between splits
            for(const auto& split : all_splits)
            {
                const nontrivial_array_t& small_subarray = split.first;
                const nontrivial_array_t& large_subarray = split.second;

                const size_t lcm
                    = std::lcm(small_subarray.strides_gcd(), large_subarray.strides_gcd());
                const size_t range_min = std::max(small_subarray.nondegenerate_min_idx(),
                                                  large_subarray.nondegenerate_min_idx());
                const size_t range_max = std::min(small_subarray.nondegenerate_max_idx(),
                                                  large_subarray.nondegenerate_max_idx());
                for(size_t possible_match = lcm * DivRoundingUp(range_min, lcm);
                    possible_match <= range_max;
                    possible_match += lcm)
                {
                    if(small_subarray.reaches(possible_match)
                       && large_subarray.reaches(possible_match))
                        return true;
                }
            }
            return false;
        }

        // returns true iff the diophantine equation
        // sum(x[i]*dimensions[i].stride()) == idx_to_check
        // has a solution in valid range, i.e., a solution such that 0 <= x[i] < dimensions[i].length()
        // for all x[i]
        bool reaches(size_t idx_to_check) const
        {
            if(size() == 0)
                throw std::logic_error("nontrivial_array_t::reaches invoked on an empty array...");
            if(idx_to_check == 0)
                return true; // trivial homogeneouys solution to homogeneous equation
            switch(size())
            {
            case 1:
            {
                // trivial equation:
                return idx_to_check % dimensions[0].stride() == 0
                       && idx_to_check <= dimensions[0].idx_last_entry();
            }
            case 2:
            {
                const size_t& s0 = dimensions[0].stride();
                const size_t& s1 = dimensions[1].stride();
                // we need to find solutions to p*s0 + q*s1 = idx_to_check;
                ptrdiff_t  p, q; // Bezout's coefficients
                const auto gcd = ext_euclide_gcd(s0, s1, p, q);
                if(idx_to_check % gcd != 0)
                    return false;
                // --> p*s0 + q*s1 = gcd
                const ptrdiff_t scale = static_cast<ptrdiff_t>(idx_to_check / gcd);
                p *= scale;
                q *= scale;
                // --> p*s0 + q*s1 = idx_to_check, now (particular solution)
#ifndef NDEBUG
                // check the particular solution
                if(p * static_cast<ptrdiff_t>(s0) + q * static_cast<ptrdiff_t>(s1)
                   != static_cast<ptrdiff_t>(idx_to_check))
                {
                    std::stringstream info;
                    info << "Incorrect particular solution: \n"
                         << "\t(p, q) = (" << p << ", " << q << ")\n"
                         << "\tp*s0 + q*s1 = "
                         << p * static_cast<ptrdiff_t>(s0) + q * static_cast<ptrdiff_t>(s1)
                         << " != " << idx_to_check << "\n";
                    throw std::logic_error(info.str());
                }
#endif
                const ptrdiff_t l0 = static_cast<ptrdiff_t>(dimensions[0].length());
                const ptrdiff_t l1 = static_cast<ptrdiff_t>(dimensions[1].length());
                // check if a particular solution exists in range, i.e., if there is
                // an integer k such that
                // 0 <= p + k * s1 <= dimensions[0].length() - 1;
                // and
                // 0 <= q - k * s0 <= dimensions[1].length() - 1;
                // then a solution exists and idx_to_check can be reached.
                const ptrdiff_t min_k = std::max(divUp(-p, s1), divUp(q - l1 + 1, s0));
                const ptrdiff_t max_k = std::min(divDown(l0 - 1 - p, s1), divDown(q, s0));
                return min_k <= max_k;
            }
            default:
            {
                // linear diophantine equation with more than 2 unknowns
                // --> scope possible solutions
                // TODO: refine logic below...
                auto sub_axes = dimensions;
                sub_axes.erase(sub_axes.begin()); // remove the dimensions[0]
                nontrivial_array_t sub_array(sub_axes);
                for(size_t k = 1; k * dimensions[0].stride() <= idx_to_check; k++)
                {
                    if(sub_array.reaches(idx_to_check - k * dimensions[0].stride()))
                        return true;
                }
                return false;
            }
            }
        }
        /**
         * @brief computes the greatest common divisor between two (strictly positive) integers
         * via the extended Euclid algorithm, with Bezout's coefficients p and q such that
         * gcd(a, b) = p*a + q*b as a side result.
         * @param[in] a, b: strictly positive integers
         * @param[out] p, q: Bezout's coefficients
         * returns greatest common divisor between a and b
         */
        static size_t ext_euclide_gcd(size_t r_k, size_t r_kp1, ptrdiff_t& p, ptrdiff_t& q)
        {
            if(r_k == 0 || r_kp1 == 0)
                throw std::invalid_argument(
                    "nontrivial_array_t::ext_euclide_gcd: invalid (zero) value for a or b");
#ifndef NDEBUG
            // save for consistency check
            const ptrdiff_t a = static_cast<ptrdiff_t>(r_k);
            const ptrdiff_t b = static_cast<ptrdiff_t>(r_kp1);
#endif
            p = 1, q = 0;
            ptrdiff_t  p_kp1 = 0, q_kp1 = 1;
            const bool swap_needed = r_k < r_kp1;
            if(swap_needed)
                std::swap(r_k, r_kp1);
            while(r_kp1 != 0)
            {
                size_t    r_kp2 = r_k % r_kp1;
                ptrdiff_t ratio = (r_k / r_kp1);
                ptrdiff_t p_kp2 = p - ratio * p_kp1;
                ptrdiff_t q_kp2 = q - ratio * q_kp1;
                r_k             = r_kp1;
                r_kp1           = r_kp2;
                q = q_kp1, p = p_kp1;
                q_kp1 = q_kp2, p_kp1 = p_kp2;
            }
            if(swap_needed)
                std::swap(p, q);
#ifndef NDEBUG
            // check on Bezout's coefficients
            if(p * a + q * b != static_cast<ptrdiff_t>(r_k))
            {
                std::stringstream info;
                info << "Incorrect Bezout's coefficient: \n"
                     << "\tcomputed gcd(" << a << ", " << b << "): " << r_k << "\n"
                     << "\t(p, q) = (" << p << ", " << q << ")\n"
                     << "\tp*s0 + q*s1 = " << p * a + q * b << "\n";
                throw std::logic_error(info.str());
            }
#endif
            return r_k;
        }
        // returns the smallest value x s.t. x*b >= a regardless of the sign of a (needs b > 0)
        // NOTE: different than DivRoundingUp for negative values of a
        static inline ptrdiff_t divUp(ptrdiff_t a, ptrdiff_t b)
        {
            return a / b + (a % b > 0 ? 1 : 0);
        }
        // returns the largest value x s.t. x*b <= a regardless of the sign of a (needs b > 0)
        static inline ptrdiff_t divDown(ptrdiff_t a, ptrdiff_t b)
        {
            return a / b - (a % b < 0 ? 1 : 0);
        }
    };
}

bool array_valid(const std::vector<size_t>& length,
                 const std::vector<size_t>& stride,
                 const int                  verbose)
{
    try
    {
        nontrivial_array_t array(length, stride);
        return !array.is_self_aliasing();
    }
    catch(const array_validator_exception& e)
    {
        if(verbose)
            std::cout << e.what() << std::endl;
        return false;
    }
    catch(...)
    {
        throw;
    }
}
