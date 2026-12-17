/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#ifndef EIGHTHORDERDERIVATIVES_HPP_
#define EIGHTHORDERDERIVATIVES_HPP_

#include "Cell.hpp"
#include "DimensionDefinitions.hpp"
#include "Tensor.hpp"
#include "UserVariables.hpp"
#include <array>

/// Centred eighth-order finite differences (stencil radius 4, so
/// num_ghosts >= 4) with eighth-difference Kreiss-Oliger dissipation.
/// The advection derivatives are centred, unlike the lopsided ones of
/// FourthOrderDerivatives and SixthOrderDerivatives.
class EighthOrderDerivatives
{
  public:
    const double m_dx;

  private:
    const double m_one_over_dx;
    const double m_one_over_dx2;

  public:
    EighthOrderDerivatives(double dx)
        : m_dx(dx), m_one_over_dx(1 / dx), m_one_over_dx2(1 / (dx * dx))
    {
    }

    template <class data_t>
    ALWAYS_INLINE data_t diff1(const double *in_ptr, const int idx,
                               const int stride) const
    {
        auto in = SIMDIFY<data_t>(in_ptr);

        data_t weight_vvfar = 3.57142857142857142857e-3; // 1/280
        data_t weight_vfar = 3.80952380952380952381e-2;  // 4/105
        data_t weight_far = 2.00000000000000000000e-1;   // 1/5
        data_t weight_near = 8.00000000000000000000e-1;  // 4/5

        // NOTE: if you have been sent here by the debugger because of
        // EXC_BAD_ACCESS  or something similar you might be trying to take
        // derivatives without ghost points.
        return (weight_vvfar * (data_t(in[idx - 4 * stride]) -
                                data_t(in[idx + 4 * stride])) +
                weight_vfar * (data_t(in[idx + 3 * stride]) -
                               data_t(in[idx - 3 * stride])) +
                weight_far * (data_t(in[idx - 2 * stride]) -
                              data_t(in[idx + 2 * stride])) +
                weight_near *
                    (data_t(in[idx + stride]) - data_t(in[idx - stride]))) *
               m_one_over_dx;
    }

    // Writes directly into the vars object - use this wherever possible
    template <class data_t, template <typename> class vars_t>
    void diff1(vars_t<Tensor<1, data_t>> &d1, const Cell<data_t> &current_cell,
               int direction) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        d1.enum_mapping(
            [&](const int &ivar, Tensor<1, data_t> &var)
            {
                var[direction] = diff1<data_t>(
                    current_cell.get_box_pointers().m_in_ptr[ivar], in_index,
                    stride);
            });
    }

    /// Calculates all first derivatives and returns as variable type specified
    /// by the template parameter
    template <template <typename> class vars_t, class data_t>
    auto diff1(const Cell<data_t> &current_cell) const
    {
        const auto in_index = current_cell.get_in_index();
        const auto strides = current_cell.get_box_pointers().m_in_stride;
        vars_t<Tensor<1, data_t>> d1;
        d1.enum_mapping(
            [&](const int &ivar, Tensor<1, data_t> &var)
            {
                FOR(idir)
                {
                    var[idir] = diff1<data_t>(
                        current_cell.get_box_pointers().m_in_ptr[ivar],
                        in_index, strides[idir]);
                }
            });
        return d1;
    }

    template <class data_t>
    void diff1(Tensor<1, data_t> &diff_value, const Cell<data_t> &current_cell,
               int direction, int ivar) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        diff_value[direction] = diff1<data_t>(
            current_cell.get_box_pointers().m_in_ptr[ivar], in_index, stride);
    }

    template <class data_t, int num_vars>
    void diff1(Tensor<1, data_t> (&diff_array)[num_vars],
               const Cell<data_t> &current_cell, int direction,
               int start_var = 0) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        for (int i = start_var; i < start_var + num_vars; ++i)
        {
            diff_array[i][direction] = diff1<data_t>(
                current_cell.get_box_pointers().m_in_ptr[i], in_index, stride);
        }
    }

    template <class data_t>
    ALWAYS_INLINE data_t diff2(const double *in_ptr, const int idx,
                               const int stride) const
    {
        auto in = SIMDIFY<data_t>(in_ptr);

        data_t weight_vvfar = 1.78571428571428571429e-3; // 1/560
        data_t weight_vfar = 2.53968253968253968254e-2;  // 8/315
        data_t weight_far = 2.00000000000000000000e-1;   // 1/5
        data_t weight_near = 1.60000000000000000000e+0;  // 8/5
        data_t weight_local = 2.84722222222222222222e+0; // 205/72

        return (-weight_vvfar * (data_t(in[idx - 4 * stride]) +
                                 data_t(in[idx + 4 * stride])) +
                weight_vfar * (data_t(in[idx - 3 * stride]) +
                               data_t(in[idx + 3 * stride])) -
                weight_far * (data_t(in[idx - 2 * stride]) +
                              data_t(in[idx + 2 * stride])) +
                weight_near *
                    (data_t(in[idx - stride]) + data_t(in[idx + stride])) -
                weight_local * data_t(in[idx])) *
               m_one_over_dx2;
    }

    // Writes 2nd deriv directly into the vars object - use this wherever
    // possible
    template <class data_t, template <typename> class vars_t>
    void diff2(vars_t<Tensor<2, data_t>> &d2, const Cell<data_t> &current_cell,
               int direction) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        d2.enum_mapping(
            [&](const int &ivar, Tensor<2, data_t> &var)
            {
                var[direction][direction] = diff2<data_t>(
                    current_cell.get_box_pointers().m_in_ptr[ivar], in_index,
                    stride);
            });
    }

    template <class data_t>
    void diff2(Tensor<2, data_t> (&diffArray)[NUM_VARS],
               const Cell<data_t> &current_cell, int direction) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        for (int ivar = 0; ivar < NUM_VARS; ++ivar)
        {
            diffArray[ivar][direction][direction] =
                diff2<data_t>(current_cell.get_box_pointers().m_in_ptr[ivar],
                              in_index, stride);
        }
    }

    template <class data_t>
    ALWAYS_INLINE data_t mixed_diff2(const double *in_ptr, const int idx,
                                     const int stride1, const int stride2) const
    {
        auto in = SIMDIFY<data_t>(in_ptr);

        // the tensor product of the first derivative weights: d/dx1 d/dx2 =
        // sum_{i,j=1}^{4} w_i w_j (f(+i,+j) - f(+i,-j) - f(-i,+j) + f(-i,-j))
        const double w[4] = {
            8.00000000000000000000e-1, -2.00000000000000000000e-1,
            3.80952380952380952381e-2, -3.57142857142857142857e-3};

        data_t sum = 0.;
        for (int i = 1; i <= 4; ++i)
        {
            data_t inner = 0.;
            for (int j = 1; j <= 4; ++j)
            {
                inner +=
                    w[j - 1] * (data_t(in[idx + i * stride1 + j * stride2]) -
                                data_t(in[idx + i * stride1 - j * stride2]) -
                                data_t(in[idx - i * stride1 + j * stride2]) +
                                data_t(in[idx - i * stride1 - j * stride2]));
            }
            sum += w[i - 1] * inner;
        }
        return sum * m_one_over_dx2;
    }

    template <class data_t, template <typename> class vars_t>
    void mixed_diff2(vars_t<Tensor<2, data_t>> &d2,
                     const Cell<data_t> &current_cell, int direction1,
                     int direction2) const
    {
        const int stride1 =
            current_cell.get_box_pointers().m_in_stride[direction1];
        const int stride2 =
            current_cell.get_box_pointers().m_in_stride[direction2];
        const int in_index = current_cell.get_in_index();
        d2.enum_mapping(
            [&](const int &ivar, Tensor<2, data_t> &var)
            {
                auto tmp = mixed_diff2<data_t>(
                    current_cell.get_box_pointers().m_in_ptr[ivar], in_index,
                    stride1, stride2);
                var[direction1][direction2] = tmp;
                var[direction2][direction1] = tmp;
            });
    }

    template <class data_t>
    void mixed_diff2(Tensor<2, data_t> (&diffArray)[NUM_VARS],
                     const Cell<data_t> &current_cell, int direction1,
                     int direction2) const
    {
        const int stride1 =
            current_cell.get_box_pointers().m_in_stride[direction1];
        const int stride2 =
            current_cell.get_box_pointers().m_in_stride[direction2];
        const int in_index = current_cell.get_in_index();
        for (int ivar = 0; ivar < NUM_VARS; ++ivar)
        {
            data_t diff2_value = mixed_diff2<data_t>(
                current_cell.get_box_pointers().m_in_ptr[ivar], in_index,
                stride1, stride2);
            diffArray[ivar][direction1][direction2] = diff2_value;
            diffArray[ivar][direction2][direction1] = diff2_value;
        }
    }

    template <typename data_t> struct Detector;

    /// Calculates all second derivatives and returns as variable type specified
    /// by the template parameter
    template <template <typename> class vars_t, class data_t>
    auto diff2(const Cell<data_t> &current_cell) const
    {
        vars_t<Tensor<2, data_t>> d2;
        const auto in_index = current_cell.get_in_index();
        const auto strides = current_cell.get_box_pointers().m_in_stride;
        d2.enum_mapping(
            [&](const int &ivar, Tensor<2, data_t> &var)
            {
                FOR(dir1) // First calculate the repeated derivatives
                {
                    var[dir1][dir1] = diff2<data_t>(
                        current_cell.get_box_pointers().m_in_ptr[ivar],
                        in_index, strides[dir1]);
                    for (int dir2 = 0; dir2 < dir1; ++dir2)
                    {
                        auto tmp = mixed_diff2<data_t>(
                            current_cell.get_box_pointers().m_in_ptr[ivar],
                            in_index, strides[dir1], strides[dir2]);
                        var[dir1][dir2] = tmp;
                        var[dir2][dir1] = tmp;
                    }
                }
            });
        return d2;
    }

  protected: // Let's keep this protected ... we may want to change the
             // advection calculation
    // Centred: the same stencil as diff1 for either sign of the shift
    template <class data_t, class mask_t>
    ALWAYS_INLINE data_t advection_term(const double *in_ptr, const int idx,
                                        const data_t &vec_comp,
                                        const int stride,
                                        const mask_t shift_positive) const
    {
        return vec_comp * diff1<data_t>(in_ptr, idx, stride);
    }

  public:
    template <class data_t, template <typename> class vars_t>
    void add_advection(vars_t<data_t> &vars, const Cell<data_t> &current_cell,
                       const data_t &vec_comp, const int dir) const
    {
        const int stride = current_cell.get_box_pointers().m_in_stride[dir];
        auto shift_positive = simd_compare_gt(vec_comp, 0.0);
        const int in_index = current_cell.get_in_index();
        vars.enum_mapping(
            [&](const int &ivar, data_t &var)
            {
                var += advection_term(
                    current_cell.get_box_pointers().m_in_ptr[ivar], in_index,
                    vec_comp, stride, shift_positive);
            });
    }

    template <class data_t>
    void add_advection(data_t (&out)[NUM_VARS],
                       const Cell<data_t> &current_cell, const data_t &vec_comp,
                       const int dir) const
    {
        const int stride = current_cell.get_box_pointers().m_in_stride[dir];
        auto shift_positive = simd_compare_gt(vec_comp, 0.0);
        const int in_index = current_cell.get_in_index();
        for (int ivar = 0; ivar < NUM_VARS; ++ivar)
        {
            out[ivar] +=
                advection_term(current_cell.get_box_pointers().m_in_ptr[ivar],
                               in_index, vec_comp, stride, shift_positive);
        }
    }

    /// Calculates all second derivatives and returns as variable type specified
    /// by the template parameter
    template <template <typename> class vars_t, class data_t>
    auto advection(const Cell<data_t> &current_cell,
                   const Tensor<1, data_t> &vector) const
    {
        const auto in_index = current_cell.get_in_index();
        const auto strides = current_cell.get_box_pointers().m_in_stride;
        vars_t<data_t> advec;
        advec.enum_mapping(
            [&](const int &ivar, data_t &var)
            {
                var = 0.;
                FOR(dir)
                {
                    const auto shift_positive =
                        simd_compare_gt(vector[dir], 0.0);
                    var += advection_term(
                        current_cell.get_box_pointers().m_in_ptr[ivar],
                        in_index, vector[dir], strides[dir], shift_positive);
                }
            });
        return advec;
    }

    // Eighth-difference Kreiss-Oliger dissipation, -(D_+ D_-)^4 dx^7 / 2^8,
    // with the sign included so that a positive factor damps (as for the
    // sixth difference of SixthOrderDerivatives, it is 1/dx at the Nyquist
    // frequency)
    template <class data_t>
    ALWAYS_INLINE data_t dissipation_term(const double *in_ptr, const int idx,
                                          const int stride) const
    {
        const auto in = SIMDIFY<data_t>(in_ptr);
        data_t weight_vvfar = 3.906250e-3; // 1/256
        data_t weight_vfar = 3.125000e-2;  // 8/256
        data_t weight_far = 1.093750e-1;   // 28/256
        data_t weight_near = 2.187500e-1;  // 56/256
        data_t weight_local = 2.734375e-1; // 70/256

        return (-weight_vvfar * (data_t(in[idx - 4 * stride]) +
                                 data_t(in[idx + 4 * stride])) +
                weight_vfar * (data_t(in[idx - 3 * stride]) +
                               data_t(in[idx + 3 * stride])) -
                weight_far * (data_t(in[idx - 2 * stride]) +
                              data_t(in[idx + 2 * stride])) +
                weight_near *
                    (data_t(in[idx - stride]) + data_t(in[idx + stride])) -
                weight_local * data_t(in[idx])) *
               m_one_over_dx;
    }

    template <class data_t, template <typename> class vars_t>
    void add_dissipation(vars_t<data_t> &vars, const Cell<data_t> &current_cell,
                         const data_t factor, const int direction) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        vars.enum_mapping(
            [&](const int &ivar, data_t &var)
            {
                var +=
                    factor * dissipation_term<data_t>(
                                 current_cell.get_box_pointers().m_in_ptr[ivar],
                                 in_index, stride);
            });
    }

    template <class data_t, template <typename> class vars_t>
    void add_dissipation(vars_t<data_t> &vars, const Cell<data_t> &current_cell,
                         const data_t factor) const
    {
        const auto in_index = current_cell.get_in_index();
        vars.enum_mapping(
            [&](const int &ivar, data_t &var)
            {
                FOR(dir)
                {
                    const auto stride =
                        current_cell.get_box_pointers().m_in_stride[dir];
                    var += factor *
                           dissipation_term<data_t>(
                               current_cell.get_box_pointers().m_in_ptr[ivar],
                               in_index, stride);
                }
            });
    }

    template <class data_t>
    void add_dissipation(data_t (&out)[NUM_VARS],
                         const Cell<data_t> &current_cell, const data_t factor,
                         const int direction) const
    {
        const int stride =
            current_cell.get_box_pointers().m_in_stride[direction];
        const int in_index = current_cell.get_in_index();
        for (int ivar = 0; ivar < NUM_VARS; ++ivar)
        {
            out[ivar] +=
                factor * dissipation_term<data_t>(
                             current_cell.get_box_pointers().m_in_ptr[ivar],
                             in_index, stride);
        }
    }
};

#endif /* EIGHTHORDERDERIVATIVES_HPP_ */
